"""Hard per-run guardrails for Kanban workers: budgets, context ceiling, and resume checkpoints.

A dispatched Kanban worker runs unattended; unbounded prompt/token, API-call, tool-call and
wall-clock use is what produced the 183.9M-prompt-token overnight audit. Guardrails arm only
for the dispatcher-owned worker (``agent.delegation_context.owned_kanban_task()``), so
ordinary chat, cron and in-process ``delegate_task`` children are unchanged.

Defaults (override with ``kanban.worker_budget.*`` / ``kanban.worker_context_ceiling_tokens``
in ``config.yaml`` or per-run ``HERMES_WORKER_*`` env vars; ``0`` disables one cap). An opt-in
``kanban.worker_budget.per_profile.<profile>`` or ``per_workspace_kind.<kind>`` map overrides
individual caps for one profile / workspace kind without changing the global defaults;
precedence is env > per_profile > per_workspace_kind > global default:

* ``max_tokens`` 8_000_000 (cumulative prompt + completion tokens)
* ``max_api_calls`` 120
* ``max_tool_calls`` 400
* ``max_wall_seconds`` 3600 (tightened when a task pins ``max_runtime_seconds``: the worker
  stops a checkpoint headroom — plus any spawn-to-init lag measured from
  ``task_runs.started_at`` — BEFORE the dispatcher's ``enforce_max_runtime`` SIGTERM deadline)
* ``worker_context_ceiling_tokens`` 160_000 (further capped at 75% of the model window)

At 80% of any cap a one-time wrap-up notice is appended to the newest tool result (cache
safe — never a synthetic user/system row). At a hard cap the turn stops BEFORE the next model
call: a resume checkpoint (usage, session id, workspace, deliverables preserved on disk, last
step, remaining uncommitted diff, resume hint) is written as a board comment plus a
``worker_guardrail_stop`` payload on the run's terminal ``timed_out`` record, and the final
response is that handoff. The run record carries a machine-readable ``stop_reason``
(``worker_budget`` / ``worker_context_ceiling``, see :func:`classify_guardrail_stop`) so the
dispatcher books it as a resumable checkpoint instead of a crash: ``consecutive_failures`` is
not charged, the card requeues to ``ready`` up to ``kanban.guardrail_max_continuations``
(default 3) continuations, and past the bound it parks ``blocked`` + ``gave_up`` with reason
``guardrail_continuations_exhausted`` for triage. Nothing is truncated silently and the
workspace/deliverables are never cleaned up or reset by this path.

Over the worker context ceiling the existing compressor is asked to compact the request first
(through the same ``_compress_context`` seam); if the request still does not fit (or
compression is unavailable/exhausted) the worker checkpoints and stops instead of resending a
growing prompt.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 8_000_000
DEFAULT_MAX_API_CALLS = 120
DEFAULT_MAX_TOOL_CALLS = 400
DEFAULT_MAX_WALL_SECONDS = 3600
DEFAULT_CONTEXT_CEILING_TOKENS = 160_000
SOFT_LIMIT_RATIO = 0.8
MAX_WORKER_CEILING_COMPACTIONS = 2
MAX_RESUME_DELIVERABLES = 20

# Machine-readable stop reasons for a graceful guardrail checkpoint. The dispatcher keys its
# resumable-checkpoint branch on these (``kanban_db_guardrail.book_guardrail_checkpoint``);
# a crash or a non-guardrail timeout carries no stop reason and keeps the failure circuit.
STOP_REASON_WORKER_BUDGET = "worker_budget"
STOP_REASON_WORKER_CONTEXT_CEILING = "worker_context_ceiling"
RESUMABLE_GUARDRAIL_STOP_REASONS = frozenset({
    STOP_REASON_WORKER_BUDGET,
    STOP_REASON_WORKER_CONTEXT_CEILING,
})

# Graceful wall-clock checkpoint headroom. The dispatcher's ``enforce_max_runtime`` SIGTERMs a
# worker at ``task_runs.started_at + max_runtime_seconds``. The worker's own wall cap is anchored
# to that same instant (``HERMES_KANBAN_RUN_STARTED_AT``) and rolls off this margin, so its
# iteration-boundary checkpoint fires strictly before the dispatcher kills it.
GRACEFUL_CHECKPOINT_HEADROOM_MIN_SECONDS = 15.0
GRACEFUL_CHECKPOINT_HEADROOM_RATIO = 0.05
GRACEFUL_CHECKPOINT_HEADROOM_MAX_SECONDS = 180.0


def graceful_checkpoint_headroom(runtime_seconds: Any) -> float:
    """Seconds reserved before a card's ``max_runtime_seconds`` for the graceful stop."""
    try:
        runtime = float(runtime_seconds)
    except (TypeError, ValueError):
        return 0.0
    if runtime <= 0:
        return 0.0
    headroom = max(
        GRACEFUL_CHECKPOINT_HEADROOM_MIN_SECONDS,
        runtime * GRACEFUL_CHECKPOINT_HEADROOM_RATIO,
    )
    return max(0.0, min(headroom, GRACEFUL_CHECKPOINT_HEADROOM_MAX_SECONDS, runtime * 0.5))

# Cap name -> (config key under kanban.worker_budget, env override).
_BUDGET_KEYS: dict[str, tuple[str, str]] = {
    "max_tokens": ("max_tokens", "HERMES_WORKER_MAX_TOKENS"),
    "max_api_calls": ("max_api_calls", "HERMES_WORKER_MAX_API_CALLS"),
    "max_tool_calls": ("max_tool_calls", "HERMES_WORKER_MAX_TOOL_CALLS"),
    "max_wall_seconds": ("max_wall_seconds", "HERMES_WORKER_MAX_WALL_SECONDS"),
}
_CONTEXT_CEILING_ENV = "HERMES_WORKER_CONTEXT_CEILING_TOKENS"

_OFF_VALUES = frozenset({"0", "false", "no", "off", "none", "disabled"})


def _positive_number(raw: Any, *, as_int: bool = True) -> Optional[float | int]:
    """Positive number parsed from config/env; ``0``/off/invalid/bool -> ``None`` (cap off)."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if text.lower() in _OFF_VALUES:
            return None
        raw = text
    try:
        value = int(raw) if as_int else float(raw)
    except (TypeError, ValueError):
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
    if value <= 0:
        return None
    if as_int:
        value = int(value)
        return value if value > 0 else None
    return float(value)


def _first_set(*candidates: Any, as_int: bool = True) -> Optional[float | int]:
    """First candidate that is explicitly set (including explicit off/0 -> None)."""
    for candidate in candidates:
        if candidate is None:
            continue
        parsed = _positive_number(candidate, as_int=as_int)
        return parsed  # explicit 0/off returns None and stops the search
    return None


def _first_env(environ: Mapping[str, str], names: Iterable[str]) -> str:
    for name in names:
        value = str(environ.get(name, "") or "").strip()
        if value:
            return value
    return ""


def _override_entry(budget_cfg: Mapping[str, Any], section: str, key: str) -> Mapping[str, Any]:
    """One override entry (``worker_budget.<section>.<key>``) as a mapping, else ``{}``."""
    if not key:
        return {}
    section_map = budget_cfg.get(section)
    if not isinstance(section_map, Mapping):
        return {}
    entry = section_map.get(key)
    return entry if isinstance(entry, Mapping) else {}


@dataclass
class WorkerBudget:
    """Per-run cumulative caps for one Kanban worker process."""

    max_tokens: Optional[int] = DEFAULT_MAX_TOKENS
    max_api_calls: Optional[int] = DEFAULT_MAX_API_CALLS
    max_tool_calls: Optional[int] = DEFAULT_MAX_TOOL_CALLS
    max_wall_seconds: Optional[float] = DEFAULT_MAX_WALL_SECONDS
    tokens_used: int = 0
    api_calls: int = 0
    tool_calls: int = 0
    started_at: Optional[float] = None

    def start(self, now: Optional[float] = None) -> None:
        self.started_at = time.monotonic() if now is None else float(now)

    def elapsed(self, now: Optional[float] = None) -> float:
        if self.started_at is None:
            self.started_at = time.monotonic() if now is None else float(now)
        current = time.monotonic() if now is None else float(now)
        return max(0.0, current - float(self.started_at))

    def observe_tokens(self, total_tokens: Any) -> None:
        try:
            total = int(total_tokens or 0)
        except (TypeError, ValueError):
            return
        self.tokens_used = max(self.tokens_used, total)

    def record_api_call(self, count: int = 1) -> None:
        self.api_calls += max(0, int(count))

    def record_tool_calls(self, count: int = 1) -> None:
        self.tool_calls += max(0, int(count))

    def snapshot(self, now: Optional[float] = None) -> dict[str, Any]:
        return {
            "tokens": {"used": self.tokens_used, "limit": self.max_tokens},
            "api_calls": {"used": self.api_calls, "limit": self.max_api_calls},
            "tool_calls": {"used": self.tool_calls, "limit": self.max_tool_calls},
            "wall_seconds": {"used": round(self.elapsed(now), 1), "limit": self.max_wall_seconds},
        }

    def _hit(self, cap: str, used: float, limit: Optional[float], ratio: float) -> bool:
        return bool(limit and limit > 0 and used >= ratio * float(limit))

    def soft_hit(self, now: Optional[float] = None) -> Optional[str]:
        """First cap at/over the 80% wrap-up threshold, or ``None``."""
        checks = (
            ("tokens", self.tokens_used, self.max_tokens),
            ("api_calls", self.api_calls, self.max_api_calls),
            ("tool_calls", self.tool_calls, self.max_tool_calls),
            ("wall_seconds", self.elapsed(now), self.max_wall_seconds),
        )
        for cap, used, limit in checks:
            if self._hit(cap, used, limit, SOFT_LIMIT_RATIO):
                return cap
        return None

    def exceeded(self, now: Optional[float] = None) -> Optional[str]:
        """First cap at/over its hard limit, or ``None``."""
        checks = (
            ("wall_seconds", self.elapsed(now), self.max_wall_seconds),
            ("tokens", self.tokens_used, self.max_tokens),
            ("api_calls", self.api_calls, self.max_api_calls),
            ("tool_calls", self.tool_calls, self.max_tool_calls),
        )
        for cap, used, limit in checks:
            if self._hit(cap, used, limit, 1.0):
                return cap
        return None


def _config_section(config: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    if isinstance(config, Mapping):
        section = config.get("kanban")
        return section if isinstance(section, Mapping) else {}
    try:
        from hermes_cli.config import load_config_readonly

        loaded = load_config_readonly() or {}
        section = loaded.get("kanban") if isinstance(loaded, Mapping) else None
        return section if isinstance(section, Mapping) else {}
    except Exception:  # health: allow BLE001 -- unreadable config falls back to safe defaults
        return {}


def resolve_worker_budget(
    *,
    config: Optional[Mapping[str, Any]] = None,
    env: Optional[Mapping[str, str]] = None,
    profile: Optional[str] = None,
    workspace_kind: Optional[str] = None,
    task_max_runtime: Any = None,
    run_started_at: Any = None,
    now_epoch: Optional[float] = None,
) -> WorkerBudget:
    """Build the per-run caps from defaults < config ``kanban.worker_budget`` < per_workspace_kind
    < per_profile < env overrides.

    ``profile`` defaults to the dispatcher-pinned ``HERMES_PROFILE_NAME``/``HERMES_PROFILE`` and
    ``workspace_kind`` to ``HERMES_KANBAN_WORKSPACE_KIND`` (both set at worker spawn), so the
    ``worker_budget.per_profile`` / ``per_workspace_kind`` maps resolve without extra config
    plumbing. ``HERMES_WORKER_*`` env values override everything; an explicit off/0 disables that
    cap at the winning level. ``task_max_runtime`` (or ``HERMES_KANBAN_MAX_RUNTIME_SECONDS``)
    tightens wall-clock: the worker stops ``graceful_checkpoint_headroom(runtime)`` plus any
    spawn-to-init lag (measured from ``run_started_at`` / ``HERMES_KANBAN_RUN_STARTED_AT``) BEFORE
    the dispatcher's ``enforce_max_runtime`` SIGTERM at
    ``task_runs.started_at + max_runtime_seconds``. An explicitly disabled wall cap (``0``/off)
    stays disabled.
    """
    environ = os.environ if env is None else env
    section = _config_section(config)
    budget_cfg = section.get("worker_budget")
    budget_cfg = budget_cfg if isinstance(budget_cfg, Mapping) else {}
    defaults = {
        "max_tokens": DEFAULT_MAX_TOKENS,
        "max_api_calls": DEFAULT_MAX_API_CALLS,
        "max_tool_calls": DEFAULT_MAX_TOOL_CALLS,
        "max_wall_seconds": DEFAULT_MAX_WALL_SECONDS,
    }
    resolved_profile = (
        str(profile if profile is not None else _first_env(environ, ("HERMES_PROFILE_NAME", "HERMES_PROFILE"))).strip()
    )
    resolved_kind = str(
        workspace_kind if workspace_kind is not None else _first_env(environ, ("HERMES_KANBAN_WORKSPACE_KIND",))
    ).strip()
    per_profile = _override_entry(budget_cfg, "per_profile", resolved_profile)
    per_workspace_kind = _override_entry(budget_cfg, "per_workspace_kind", resolved_kind)
    values: dict[str, Any] = {}
    for name, (cfg_key, env_key) in _BUDGET_KEYS.items():
        if str(environ.get(env_key, "")).strip() != "":
            raw = environ.get(env_key)
        elif cfg_key in per_profile:
            raw = per_profile.get(cfg_key)
        elif cfg_key in per_workspace_kind:
            raw = per_workspace_kind.get(cfg_key)
        elif cfg_key in budget_cfg:
            raw = budget_cfg.get(cfg_key)
        else:
            raw = defaults[name]
        parsed = _first_set(raw, as_int=(name != "max_wall_seconds"))
        values[name] = parsed

    runtime_raw = environ.get("HERMES_KANBAN_MAX_RUNTIME_SECONDS") if task_max_runtime is None else task_max_runtime
    runtime = _positive_number(runtime_raw, as_int=False)
    wall = values["max_wall_seconds"]
    if runtime is not None and wall is not None:
        runtime_limit = float(runtime) - graceful_checkpoint_headroom(runtime)
        anchor = _positive_number(
            environ.get("HERMES_KANBAN_RUN_STARTED_AT") if run_started_at is None else run_started_at,
            as_int=False,
        )
        if anchor is not None:
            current = time.time() if now_epoch is None else float(now_epoch)
            runtime_limit -= max(0.0, current - float(anchor))
        wall = min(float(wall), max(0.1, runtime_limit))
    values["max_wall_seconds"] = wall
    return WorkerBudget(**values)


def resolve_worker_context_ceiling(
    *, config: Optional[Mapping[str, Any]] = None, env: Optional[Mapping[str, str]] = None
) -> Optional[int]:
    """Configured worker context ceiling in tokens (``None`` = disabled)."""
    environ = os.environ if env is None else env
    section = _config_section(config)
    if str(environ.get(_CONTEXT_CEILING_ENV, "")).strip() != "":
        raw: Any = environ.get(_CONTEXT_CEILING_ENV)
    elif "worker_context_ceiling_tokens" in section:
        raw = section.get("worker_context_ceiling_tokens")
    else:
        raw = DEFAULT_CONTEXT_CEILING_TOKENS
    return _positive_number(raw, as_int=True)


def init_worker_guardrails(agent: Any, config: Optional[Mapping[str, Any]] = None) -> Optional[WorkerBudget]:
    """Arm guardrails once on a dispatcher-owned worker; no-op for every other execution."""
    from agent.delegation_context import owned_kanban_task

    existing = getattr(agent, "worker_budget", None)
    if isinstance(existing, WorkerBudget):
        return existing
    if not owned_kanban_task():
        return None
    budget = resolve_worker_budget(config=config)
    budget.start()
    agent.worker_budget = budget
    agent.worker_context_ceiling_tokens = resolve_worker_context_ceiling(config=config)
    agent._worker_budget_wrapup_injected = False
    agent._worker_ceiling_compactions = 0
    agent._worker_guardrail_stop_recorded = False
    logger.info(
        "worker guardrails armed: max_tokens=%s max_api_calls=%s max_tool_calls=%s "
        "max_wall_seconds=%s context_ceiling=%s",
        budget.max_tokens, budget.max_api_calls, budget.max_tool_calls,
        budget.max_wall_seconds, agent.worker_context_ceiling_tokens,
    )
    return budget


def _worker_budget(agent: Any) -> Optional[WorkerBudget]:
    budget = getattr(agent, "worker_budget", None)
    return budget if isinstance(budget, WorkerBudget) else None


def observe_worker_usage(agent: Any) -> Optional[dict[str, Any]]:
    """Fold the agent's cumulative session token totals into the worker budget."""
    budget = _worker_budget(agent)
    if budget is None:
        return None
    try:
        total = int(getattr(agent, "session_prompt_tokens", 0) or 0) + int(
            getattr(agent, "session_completion_tokens", 0) or 0
        )
    except (TypeError, ValueError):
        total = 0
    budget.observe_tokens(total)
    return budget.snapshot()


def check_worker_budget_for_iteration(agent: Any) -> Optional[str]:
    """Return ``worker_budget_exhausted(<cap>)`` before the next model call, else ``None``."""
    budget = _worker_budget(agent)
    if budget is None:
        return None
    observe_worker_usage(agent)
    cap = budget.exceeded()
    return f"worker_budget_exhausted({cap})" if cap else None


def note_worker_api_call(agent: Any) -> None:
    budget = _worker_budget(agent)
    if budget is not None:
        budget.record_api_call()


def record_worker_tool_calls(agent: Any, count: int) -> None:
    budget = _worker_budget(agent)
    if budget is not None:
        budget.record_tool_calls(count)


def build_worker_budget_wrapup_notice(snapshot: Mapping[str, Any], soft_cap: str) -> str:
    usage = snapshot.get(soft_cap, {}) if isinstance(snapshot, Mapping) else {}
    used, limit = usage.get("used"), usage.get("limit")
    return (
        f"[SYSTEM NOTICE — worker budget wrap-up ({soft_cap}: {used}/{limit} at ≥80%)] "
        "Stop new discovery/verification work now. Persist the current deliverable to disk "
        "and to the board first: post a concise resume checkpoint with `kanban_comment` "
        "(what is done, files/artifacts preserved, exact next step), then finish with "
        "`kanban_complete(summary=..., artifacts=[...])`, "
        "`kanban_request_review(summary=...)`, or `kanban_block(reason=...)`. "
        "Do not start another broad read or long-running process."
    )


def maybe_inject_worker_budget_wrapup(agent: Any, messages: Any) -> bool:
    """Append the one-time soft-limit notice to the newest tool result (cache-safe)."""
    if getattr(agent, "_interrupt_requested", False):
        return False
    budget = _worker_budget(agent)
    if budget is None or getattr(agent, "_worker_budget_wrapup_injected", False):
        return False
    observe_worker_usage(agent)
    soft_cap = budget.soft_hit()
    if soft_cap is None:
        return False
    from agent.context_compressor import _DB_PERSISTED_MARKER

    if not messages or not isinstance(messages[-1], dict):
        return False
    message = messages[-1]
    if message.get("role") != "tool" or message.get(_DB_PERSISTED_MARKER):
        return False
    notice = build_worker_budget_wrapup_notice(budget.snapshot(), soft_cap)
    content = message.get("content", "")
    if isinstance(content, str):
        message["content"] = content + f"\n\n{notice}"
    elif isinstance(content, list) or content is None:
        message["content"] = [*(content or []), {"type": "text", "text": notice}]
    else:
        return False
    agent._worker_budget_wrapup_injected = True
    logger.info("Worker budget wrap-up notice injected (%s at %s)", soft_cap, budget.snapshot()[soft_cap])
    return True


def effective_worker_context_ceiling(agent: Any) -> Optional[int]:
    """Hard worker context ceiling, bounded by 75% of the model window when known.

    Returns ``None`` for non-worker agents (no armed guardrails), when the ceiling is
    explicitly disabled (``0``/``None``), or when no ceiling applies.
    """
    _unset = object()
    raw = getattr(agent, "worker_context_ceiling_tokens", _unset)
    if raw is _unset:
        if not isinstance(getattr(agent, "worker_budget", None), WorkerBudget):
            return None
        raw = DEFAULT_CONTEXT_CEILING_TOKENS
    if raw is None or isinstance(raw, bool):
        return None
    try:
        configured_int = int(raw)
    except (TypeError, ValueError):
        return None
    if configured_int <= 0:
        return None
    window = None
    compressor = getattr(agent, "context_compressor", None)
    for source in (compressor, agent):
        candidate = getattr(source, "context_length", None) if source is not None else None
        if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate > 0:
            window = candidate
            break
    if window:
        return min(configured_int, int(window * 0.75))
    return configured_int


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif block is not None:
                parts.append(str(block))
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _tool_call_name(call: Any) -> str:
    if isinstance(call, dict):
        fn = call.get("function")
        if isinstance(fn, dict):
            return str(fn.get("name") or "")
        return str(call.get("name") or "")
    fn = getattr(call, "function", None)
    return str(getattr(fn, "name", "") or getattr(call, "name", "") or "")


def _tool_call_args(call: Any) -> Mapping[str, Any]:
    raw: Any
    if isinstance(call, dict):
        fn = call.get("function")
        raw = fn.get("arguments") if isinstance(fn, dict) else call.get("arguments")
    else:
        fn = getattr(call, "function", None)
        raw = getattr(fn, "arguments", None)
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, Mapping) else {}
    return {}


_WRITE_TOOL_NAMES = frozenset({"write_file", "patch", "create_file", "edit_file", "file_write"})


def collect_worker_deliverables(agent: Any, messages: Any, workspace: Optional[str]) -> list[str]:
    """Existing file paths the worker wrote/patched, preserved in the resume checkpoint."""
    found: set[str] = set()
    base = Path(workspace).expanduser() if workspace else None

    def _record(path_value: Any) -> None:
        if not isinstance(path_value, str) or not path_value.strip():
            return
        candidate = Path(path_value).expanduser()
        if not candidate.is_absolute() and base is not None:
            candidate = base / candidate
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved.is_file() and resolved.exists():
            found.add(str(resolved))

    for msg in messages or ():
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or ():
            if _tool_call_name(call) not in _WRITE_TOOL_NAMES:
                continue
            args = _tool_call_args(call)
            for key in ("path", "file_path", "filename", "target"):
                _record(args.get(key))
    for attr in ("_turn_file_mutation_paths", "_worker_guardrail_deliverables"):
        values = getattr(agent, attr, None)
        if isinstance(values, (set, list, tuple)):
            for value in values:
                _record(value)
    return sorted(found)[:MAX_RESUME_DELIVERABLES]


def _last_excerpt(messages: Any, role: str, limit: int) -> str:
    for msg in reversed(list(messages or ())):
        if not isinstance(msg, dict) or msg.get("role") != role:
            continue
        text = _message_text(msg.get("content")).strip()
        if text:
            return text[-limit:]
    return ""


def _clip(text: Any, limit: int) -> str:
    value = str(text or "").strip()
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _metadata_mapping(metadata: Any) -> Mapping[str, Any]:
    """Run-record metadata as a mapping (dict or JSON text); anything else is empty."""
    if isinstance(metadata, Mapping):
        return metadata
    if isinstance(metadata, str) and metadata.strip():
        try:
            parsed = json.loads(metadata)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, Mapping) else {}
    return {}


def classify_guardrail_stop(outcome: Any, metadata: Any) -> Optional[str]:
    """Machine-readable stop reason for a guardrail checkpoint run, else ``None``.

    A guardrail stop is a closed run whose metadata names one of the resumable stop reasons
    (``stop_reason``, or the legacy ``guardrail`` key) and whose outcome is ``timed_out``
    (the checkpoint was requeued) or ``gave_up`` (the continuation bound was exhausted). A
    genuine crash, a non-guardrail timeout, or a completed run never classifies.
    """
    meta = _metadata_mapping(metadata)
    reason = meta.get("stop_reason") or meta.get("guardrail")
    if not isinstance(reason, str) or reason not in RESUMABLE_GUARDRAIL_STOP_REASONS:
        return None
    if str(outcome or "") not in {"timed_out", "gave_up"}:
        return None
    return reason


def collect_workspace_diff_summary(workspace: Optional[str], *, timeout: float = 5.0) -> str:
    """Bounded read-only summary of uncommitted work in the worker workspace ('' if unknown).

    Feeds the resume comment so the next attempt sees what is already on disk and what is
    still uncommitted. Never mutates the tree and fails open (non-git workspace, missing git,
    timeout -> ``""``).
    """
    if not workspace:
        return ""
    if not os.path.exists(os.path.join(str(workspace), ".git")):
        return ""  # not a git checkout (scratch dir): skip the subprocess entirely

    def _git(*args: str) -> Optional[str]:
        try:
            result = subprocess.run(
                ["git", "-C", str(workspace), *args],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout if result.returncode == 0 else None

    status = _git("status", "--porcelain", "--untracked-files=normal")
    if status is None:
        return ""
    entries = [line for line in status.splitlines() if line.strip()]
    if not entries:
        return "working tree clean"
    tracked = sum(1 for line in entries if not line.startswith("??"))
    untracked = len(entries) - tracked
    added = deleted = 0
    for extra in ((), ("--cached",)):
        numstat = _git("diff", "--numstat", *extra)
        for row in (numstat or "").splitlines():
            parts = row.split("\t")
            if len(parts) >= 2:
                added += int(parts[0]) if parts[0].isdigit() else 0
                deleted += int(parts[1]) if parts[1].isdigit() else 0
    bits: list[str] = []
    if tracked:
        bits.append(f"{tracked} changed (+{added}/-{deleted})")
    if untracked:
        bits.append(f"{untracked} untracked")
    return _clip("; ".join(bits) or f"{len(entries)} entries", 180)


def build_worker_stop_checkpoint(
    agent: Any, *, kind: str, reason: str, messages: Any, usage: Optional[Mapping[str, Any]] = None
) -> dict[str, Any]:
    """Structured resume state for a graceful guardrail stop (pure; no I/O)."""
    from agent.delegation_context import owned_kanban_task

    workspace = (
        os.environ.get("HERMES_KANBAN_WORKSPACE")
        or getattr(agent, "session_cwd", None)
        or os.getcwd()
    )
    budget = _worker_budget(agent)
    snapshot = dict(usage) if usage is not None else (budget.snapshot() if budget else {})
    return {
        "version": 1,
        "kind": kind,
        "stop_reason": kind,
        "reason": _clip(reason, 400),
        "task_id": owned_kanban_task() or None,
        "session_id": getattr(agent, "session_id", None),
        "workspace": str(workspace) if workspace else None,
        "branch": os.environ.get("HERMES_KANBAN_BRANCH") or None,
        "usage": snapshot,
        "deliverables": collect_worker_deliverables(agent, messages, workspace),
        "message_count": len(messages or ()),
        "last_assistant_excerpt": _last_excerpt(messages, "assistant", 400),
        "last_tool_excerpt": _last_excerpt(messages, "tool", 240),
        "resume_hint": (
            "Continue in this workspace from the on-disk state; the full transcript remains in "
            "this session's state.db. Re-verify files before editing and do not redo finished work."
        ),
    }


def render_worker_stop_comment(state: Mapping[str, Any]) -> str:
    """Compact board comment (fits ``build_worker_context``'s 2KB per-comment cap)."""
    deliverables = state.get("deliverables") or []
    files = ", ".join(f"`{p}`" for p in deliverables) if deliverables else "(no tracked file deliverables yet — check `git status` in the workspace)"
    usage = state.get("usage") or {}

    def _pair(name: str) -> str:
        item = usage.get(name) if isinstance(usage, Mapping) else None
        return f"{item.get('used')}/{item.get('limit')}" if isinstance(item, Mapping) else "?"

    body = (
        f"## Worker guardrail stop — {state.get('kind')}\n"
        f"{_clip(state.get('reason'), 300)}\n\n"
        "**Resume state** (next attempt: read this first, then verify on disk):\n"
        f"- task: `{state.get('task_id')}` · session: `{state.get('session_id')}`\n"
        f"- workspace: `{_clip(state.get('workspace'), 220)}`\n"
        f"- usage: tokens {_pair('tokens')}, api_calls {_pair('api_calls')}, "
        f"tool_calls {_pair('tool_calls')}, wall {_pair('wall_seconds')}s\n"
        f"- deliverables preserved on disk: {_clip(files, 500)}\n"
        f"- uncommitted workspace diff: {_clip(state.get('workspace_diff'), 160) or '(not captured — run `git status` in the workspace)'}\n"
        f"- last assistant step: {_clip(state.get('last_assistant_excerpt'), 260) or '(none)'}\n"
        f"- last tool: {_clip(state.get('last_tool_excerpt'), 160) or '(none)'}\n"
        f"- resume: {_clip(state.get('resume_hint'), 260)}\n"
    )
    return _clip(body, 1800)


def render_worker_stop_handoff(state: Mapping[str, Any]) -> str:
    """Human/model-readable final response for a graceful guardrail stop."""
    deliverables = state.get("deliverables") or []
    files = "\n".join(f"- `{p}`" for p in deliverables) or "- (no tracked file deliverables yet — check `git status` in the workspace)"
    return (
        f"[Worker guardrail stop — {state.get('kind')}: {state.get('reason')}]\n\n"
        "Stopped gracefully BEFORE the next model call; nothing was clipped from the transcript "
        "or workspace. A resume checkpoint is persisted on the board (comment + run event) so "
        "the next attempt continues from this state instead of starting over.\n\n"
        f"- session: `{state.get('session_id')}`\n"
        f"- workspace: `{state.get('workspace')}`\n"
        f"- deliverables preserved on disk:\n{files}\n"
        f"- uncommitted workspace diff: {_clip(state.get('workspace_diff'), 160) or '(not captured — run `git status` in the workspace)'}\n"
        f"- {state.get('resume_hint')}"
    )


def persist_worker_stop_checkpoint(agent: Any, state: dict[str, Any]) -> bool:
    """Write the checkpoint comment + close the run ``timed_out`` on the pinned board."""
    if getattr(agent, "_worker_guardrail_stop_recorded", False):
        return True
    if not state.get("task_id"):
        return False
    if "workspace_diff" not in state:
        state["workspace_diff"] = collect_workspace_diff_summary(state.get("workspace"))
    stop_reason = state.get("stop_reason") or state.get("kind")
    try:
        from hermes_cli import kanban_db as kb
        from hermes_cli import kanban_db_connect as kbc
        from hermes_cli.kanban_db_dispatch import _record_task_failure

        conn = kbc.connect()
        try:
            kb.add_comment(conn, state["task_id"], "hermes:worker-guardrail",
                           render_worker_stop_comment(state))
            _record_task_failure(
                conn, state["task_id"],
                error=_clip(f"Worker guardrail stop ({stop_reason}): {state.get('reason')}", 480),
                outcome="timed_out",
                release_claim=True,
                end_run=True,
                guardrail_stop_reason=stop_reason,
                event_payload_extra={
                    "guardrail": state["kind"],
                    "stop_reason": stop_reason,
                    "resume_state": state,
                    "deliverables": state.get("deliverables") or [],
                },
            )
        finally:
            try:
                conn.close()
            except Exception:
                pass
        agent._worker_guardrail_stop_recorded = True
        return True
    except Exception as exc:  # health: allow BLE001 -- a board write error must not unwind the worker crash path
        logger.warning("worker guardrail checkpoint write failed (%s); continuing without board record", exc)
        return False


def _record_guardrail_stop(agent: Any, state: dict[str, Any], persisted: bool) -> dict[str, Any]:
    meta = {
        "kind": state.get("kind"),
        "stop_reason": state.get("stop_reason") or state.get("kind"),
        "reason": state.get("reason"),
        "persisted": bool(persisted),
        "session_id": state.get("session_id"),
        "deliverables": list(state.get("deliverables") or []),
        "usage": state.get("usage") or {},
        "workspace_diff": state.get("workspace_diff") or "",
    }
    agent._worker_guardrail_stop = meta
    return meta


def finish_worker_budget_stop(agent: Any, *, messages: Any, reason: str) -> str:
    """Build + persist the resume handoff for a hard per-run budget cap."""
    state = build_worker_stop_checkpoint(agent, kind=STOP_REASON_WORKER_BUDGET, reason=reason, messages=messages)
    persisted = persist_worker_stop_checkpoint(agent, state)
    _record_guardrail_stop(agent, state, persisted)
    logger.warning(
        "Worker budget stop for task %s: %s (checkpoint persisted=%s, deliverables=%d)",
        state.get("task_id"), reason, persisted, len(state.get("deliverables") or []),
    )
    return render_worker_stop_handoff(state)


def finish_worker_context_ceiling_stop(
    agent: Any, *, messages: Any, ceiling: int, request_tokens: int
) -> str:
    """Build + persist the checkpoint for a request that still exceeds the context ceiling."""
    reason = f"context ceiling {int(ceiling):,} tokens exceeded (~{int(request_tokens):,} request tokens)"
    state = build_worker_stop_checkpoint(
        agent, kind=STOP_REASON_WORKER_CONTEXT_CEILING, reason=reason, messages=messages
    )
    persisted = persist_worker_stop_checkpoint(agent, state)
    _record_guardrail_stop(agent, state, persisted)
    logger.warning(
        "Worker context ceiling stop for task %s: %s (checkpoint persisted=%s)",
        state.get("task_id"), reason, persisted,
    )
    return render_worker_stop_handoff(state)


def enforce_worker_context_ceiling(
    agent: Any,
    v: Any,
    *,
    request_pressure_tokens: int,
    system_message: Any,
    effective_task_id: Any,
) -> Any:
    """Pre-API gate: compact over-ceiling worker requests, else checkpoint and stop.

    Mutates the ``PreflightGateVerdict`` ``v`` and returns it. Non-worker agents (no
    ``worker_context_ceiling_tokens``) pass through untouched.
    """
    ceiling = effective_worker_context_ceiling(agent)
    if not ceiling or int(request_pressure_tokens or 0) <= ceiling:
        return v
    from agent.turn_context_compaction import (
        _refund_api_call, _reset_retry_state_after_compaction,
    )

    attempts = int(getattr(agent, "_worker_ceiling_compactions", 0) or 0)
    can_compact = (
        bool(getattr(agent, "compression_enabled", False))
        and len(getattr(v, "messages", None) or ()) > 1
        and int(getattr(v, "compression_attempts", 0) or 0) < int(getattr(v, "max_compression_attempts", 3) or 3)
        and attempts < MAX_WORKER_CEILING_COMPACTIONS
    )
    if can_compact:
        agent._worker_ceiling_compactions = attempts + 1
        v.compression_attempts = int(getattr(v, "compression_attempts", 0) or 0) + 1
        before = v.messages
        try:
            new_messages, new_system = agent._compress_context(
                v.messages, system_message, approx_tokens=request_pressure_tokens,
                task_id=effective_task_id, trigger="worker_ceiling",
            )
        except Exception as exc:  # health: allow BLE001 -- failed compaction falls through to checkpoint-stop
            logger.warning("worker ceiling compaction failed (%s); stopping with checkpoint", exc)
            new_messages, new_system = before, v.active_system_prompt
        if new_messages is not before:
            from agent.conversation_compression import conversation_history_after_compression

            v.messages = new_messages
            v.active_system_prompt = new_system
            v.conversation_history = conversation_history_after_compression(
                agent, v.messages, v.conversation_history
            )
            _reset_retry_state_after_compaction(agent)
            v.api_call_count = _refund_api_call(agent, v.api_call_count)
            v._last_preflight_pressure = request_pressure_tokens
            v.action = "continue"
            logger.info(
                "Worker context ceiling compaction pass %d: ~%s request tokens > %s ceiling",
                agent._worker_ceiling_compactions, f"{request_pressure_tokens:,}", f"{ceiling:,}",
            )
            return v

    handoff = finish_worker_context_ceiling_stop(
        agent, messages=v.messages, ceiling=ceiling, request_tokens=request_pressure_tokens
    )
    v.api_call_count = _refund_api_call(agent, v.api_call_count)
    v.final_response = handoff
    v.failed = True
    v._turn_exit_reason = f"worker_context_ceiling({ceiling})"
    v.action = "break"
    return v


__all__ = [
    "DEFAULT_CONTEXT_CEILING_TOKENS",
    "DEFAULT_MAX_API_CALLS",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MAX_TOOL_CALLS",
    "DEFAULT_MAX_WALL_SECONDS",
    "GRACEFUL_CHECKPOINT_HEADROOM_MAX_SECONDS",
    "GRACEFUL_CHECKPOINT_HEADROOM_MIN_SECONDS",
    "GRACEFUL_CHECKPOINT_HEADROOM_RATIO",
    "RESUMABLE_GUARDRAIL_STOP_REASONS",
    "SOFT_LIMIT_RATIO",
    "STOP_REASON_WORKER_BUDGET",
    "STOP_REASON_WORKER_CONTEXT_CEILING",
    "WorkerBudget",
    "build_worker_budget_wrapup_notice",
    "build_worker_stop_checkpoint",
    "check_worker_budget_for_iteration",
    "classify_guardrail_stop",
    "collect_worker_deliverables",
    "collect_workspace_diff_summary",
    "effective_worker_context_ceiling",
    "enforce_worker_context_ceiling",
    "finish_worker_budget_stop",
    "finish_worker_context_ceiling_stop",
    "graceful_checkpoint_headroom",
    "init_worker_guardrails",
    "maybe_inject_worker_budget_wrapup",
    "note_worker_api_call",
    "observe_worker_usage",
    "persist_worker_stop_checkpoint",
    "record_worker_tool_calls",
    "render_worker_stop_comment",
    "render_worker_stop_handoff",
    "resolve_worker_budget",
    "resolve_worker_context_ceiling",
]
