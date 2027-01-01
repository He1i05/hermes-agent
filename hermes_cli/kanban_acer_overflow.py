"""Dynamic Acer overflow — Stage 3 routing plus the Stage 4 gates (design §1-§5).

Default OFF: with ``kanban.acer_overflow.enabled`` absent or false every dispatcher tick, cap,
spawn and worker policy is byte-identical to v1.0.8 — no probe, no lease, no
``acer_overflow_*`` event.  When the operator enables it, eligible ``builder``/``scout``/
``reviewer`` scratch cards (opt-in marker unless ``require_marker`` is false, no Pi-local deny
token or foreign home path) stay on the Pi while local capacity exists (``pi_first``) and spill
onto the Acer only when the Pi base cap or the assignee's local per-profile cap is full.  The
explicit opt-in markers are ``ACER-ELIGIBLE: yes`` (plain scratch-card gate),
``ACER-ELIGIBLE: remote`` (scratch card whose prose may cite read-only repo/wiki paths; host and
secret deny tokens still apply) and ``ACER-ELIGIBLE: worktree`` (a worktree card whose workspace
maps onto the Acer remote root; never routed otherwise).  Every candidate the planner skips
gets a structured ``acer_overflow_deferred`` log line naming its eligibility reason, and each
tick returns an :class:`OverflowTickSummary` (availability, eligible count, routed headroom) to
the dispatcher-health capacity warning.  The
Acer is probed over an ordered endpoint list
(``lan`` then ``tunnel``), gated on its own capacity sample and the exclusive admission lock,
and the worker's terminal policy is replaced wholesale by the validated ``acer-worker`` SSH
scope pinned to the endpoint that answered.
"""

from __future__ import annotations

import json
import logging
import os
import posixpath
import re
import subprocess
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

_LOG = logging.getLogger(__name__)

_ALLOWED_ROLES = frozenset({"builder", "scout", "reviewer"})
_DEFAULT_ROLES = ("builder", "scout", "reviewer")
_MARKER_PREFIX = "ACER-ELIGIBLE:"
_MARKER_ELIGIBLE = "ACER-ELIGIBLE: yes"
_MARKER_REMOTE = "ACER-ELIGIBLE: remote"
_MARKER_WORKTREE = "ACER-ELIGIBLE: worktree"
_MARKER_LOCAL = "ACER-LOCAL: yes"
# Exact opt-in marker line -> opt-in scope. ``remote``/``worktree`` are explicit card-author
# assertions that the work may run on the Acer; neither one ever relaxes the hard deny list.
_OPT_IN_MARKERS = {
    _MARKER_ELIGIBLE: "yes",
    _MARKER_REMOTE: "remote",
    _MARKER_WORKTREE: "worktree",
}
# Prose references to the repo / wiki that block only a plain ``ACER-ELIGIBLE: yes`` card;
# a ``remote``/``worktree`` opt-in may cite them as read-only context.
_REPO_REFERENCE_TOKENS = (
    "~/knowledge/wiki",
    "/home/juozas/knowledge/wiki",
    "~/.hermes/hermes-agent",
)
# Host / control-plane / secret paths no marker may relax.
_HARD_DENY_TOKENS = (
    "~/.hermes/scripts",
    "/home/juozas/.hermes/scripts",
    "~/.hermes/config.yaml",
    "~/.hermes/profiles/",
    "systemctl",
    "systemd",
    "loginctl",
    "journalctl",
    "acer-run",
    "acer-hermes",
    "/srv/hermes-work",
    "wiki_index",
    "knowledge_intake",
    "wiki-keeper",
    "~/.ssh/",
)
_DENY_TOKENS = _REPO_REFERENCE_TOKENS + _HARD_DENY_TOKENS
# Read-only roots a ``remote``/``worktree`` opt-in may mention as home paths.
_REPO_READONLY_ROOTS = (
    "/home/juozas/.hermes/hermes-agent",
    "/home/juozas/knowledge/wiki",
)
_HOME_PATH_RE = re.compile(r"(?:~/|/home/juozas/)[A-Za-z0-9_.\-/+@%~]*")
_DEFAULT_STATE_FILE = "~/.hermes/state/acer-overflow/availability.json"
_DEFAULT_LEASE_FILE = "~/.hermes/state/acer-overflow/leases.json"
_DEFAULT_SSH_PROFILE = "acer-worker"
_LOANER_STATE_FILE = "~/.hermes/state/acer-run/loaner-state.json"
_WARNED_MISCONFIG: set[str] = set()

# Stage 4 endpoints, admission lease and capacity gates (design §2/§3/§5).
_UNREACHABLE_PROBE_RE = re.compile(
    r"Connection refused|Connection timed out|Connection reset|Operation timed out|"
    r"No route to host|Network is unreachable|Could not resolve hostname|Connection closed",
    re.IGNORECASE,
)
_ENDPOINTS = ("lan", "tunnel")
_DEFAULT_ENDPOINT_ORDER = ("lan", "tunnel")
_DEFAULT_LAN_HOST = "192.168.8.231"
_LAN_HOST_RE = re.compile(r"^[A-Za-z0-9.:-]+$")
_AVAILABILITY_SCHEMA = 2
# The Acer locks shared with ``acer-run``/``acer-hermes-job.sh`` (design §3.2).
# The admission lock lives in the root-owned non-sticky /run/acer-hermes dir so
# fs.protected_regular=2 never blocks root's O_CREAT open; /run/lock/acer-hermes-job.lock
# stays a root-owned symlink to it for older consumers (card t_a416bd71).
_LOCK_ADMISSION = "/run/acer-hermes/acer-hermes-job.lock"
_LOCK_SHARED = "/run/lock/acer-hermes.lock"
_LOCK_CONTENTION_EXIT = 75
_LEASE_TOKEN_PREFIX = "hermes-acr-"
_LEASE_OP_TIMEOUT = 3.0
_LEASE_TTL_FLOOR = 600
_LEASE_TTL_CEILING = 86400
# Plan reasons a capacity gate / contention can produce (new ``acer_overflow_deferred`` reasons).
GATE_REASONS = frozenset({
    "acer-low-mem", "acer-load-high", "admission-lock-busy", "slice-missing", "bus-missing",
})


# ---------------------------------------------------------------------------
# Config (clamped; default OFF)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AcerOverflowConfig:
    """Effective ``kanban.acer_overflow`` settings (clamped, default off)."""

    enabled: bool = False
    roles: tuple[str, ...] = _DEFAULT_ROLES
    global_slots: int = 1
    per_profile_slots: int = 1
    max_concurrent_acer_cards: int = 1
    probe_ttl_seconds: int = 60
    probe_backoff_max_seconds: int = 600
    probe_timeout_seconds: float = 4.0
    min_mem_available_mb: int = 1024
    ssh_profile: str = _DEFAULT_SSH_PROFILE
    state_file: str = _DEFAULT_STATE_FILE
    # Safe default-deny: a card needs the explicit ``ACER-ELIGIBLE: yes`` line.  ``false`` skips
    # ONLY that marker check; every other eligibility invariant still applies.
    require_marker: bool = True
    # --- Stage 4 (design §5) ---
    pi_first: bool = True
    endpoint_order: tuple[str, ...] = _DEFAULT_ENDPOINT_ORDER
    lan_host: str = _DEFAULT_LAN_HOST
    lan_port: int = 22
    lan_connect_timeout_seconds: float = 2.0
    tunnel_connect_timeout_seconds: float = 4.0
    acer_min_mem_available_mb: int = 1536
    acer_max_load_per_core: float = 1.0
    admission_lock: bool = True
    # Staged false until the Acer host carries ``acer-ssh.slice`` + the user bus (provisioning gate).
    acer_ssh_slice: bool = False
    acer_memory_mb: int = 3072
    acer_cpu_quota: int = 150
    acer_tasks_max: int = 256
    lease_ttl_seconds: int = 14400
    lease_file: str = _DEFAULT_LEASE_FILE


def _clamped_int(value: Any, default: int, low: int, high: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if parsed < low:
        return low
    if high is not None and parsed > high:
        return high
    return parsed


def _clamped_seconds(value: Any, default: float, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if parsed != parsed:  # NaN
        return default
    return max(low, min(high, parsed))


def _strict_bool(value: Any, default: bool) -> bool:
    """Strict bool: only a literal YAML bool flips the default (``"false"``/``0`` stay default)."""
    return value if isinstance(value, bool) else default


def _clean_host(value: Any, default: str) -> str:
    """``lan_host`` clamp: absent keeps the default, anything invalid becomes ``""`` (lan off)."""
    if value is None:
        return default
    if not isinstance(value, str):
        return default
    candidate = value.strip()
    if not candidate or not _LAN_HOST_RE.match(candidate):
        return ""
    return candidate


def _parse_endpoint_order(value: Any, lan_host: str) -> tuple[str, ...]:
    """Keep known endpoint tokens, dedupe preserving order, drop ``lan`` when it is unset."""
    if isinstance(value, (list, tuple)):
        tokens = [t for t in value if isinstance(t, str) and t in _ENDPOINTS]
    elif isinstance(value, str):
        tokens = [value] if value in _ENDPOINTS else []
    else:
        tokens = list(_DEFAULT_ENDPOINT_ORDER)
    order = tuple(dict.fromkeys(tokens))
    if not lan_host:
        order = tuple(t for t in order if t != "lan")
    return order or ("tunnel",)


def _non_empty_str(value: Any, default: str) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else default


def load_acer_overflow_config(kanban_cfg: Optional[Mapping[str, Any]] = None) -> AcerOverflowConfig:
    """Parse and clamp ``kanban.acer_overflow``.  Absent/false ``enabled`` stays off."""
    if kanban_cfg is None:
        try:
            from hermes_cli.config import load_config_readonly

            section = (load_config_readonly() or {}).get("kanban")
            kanban_cfg = section if isinstance(section, Mapping) else {}
        except Exception:  # health: allow BLE001 -- an unreadable config keeps overflow off
            kanban_cfg = {}
    raw = kanban_cfg.get("acer_overflow") if isinstance(kanban_cfg, Mapping) else None
    if not isinstance(raw, Mapping):
        return AcerOverflowConfig()
    roles_raw = raw.get("roles")
    if isinstance(roles_raw, (list, tuple)):
        roles = tuple(
            dict.fromkeys(r for r in roles_raw if isinstance(r, str) and r in _ALLOWED_ROLES)
        )
    else:
        roles = _DEFAULT_ROLES
    lan_host = _clean_host(raw.get("lan_host"), _DEFAULT_LAN_HOST)
    return AcerOverflowConfig(
        enabled=raw.get("enabled") is True,
        roles=roles,
        global_slots=_clamped_int(raw.get("global_slots"), 1, 0, 2),
        per_profile_slots=_clamped_int(raw.get("per_profile_slots"), 1, 0, 1),
        max_concurrent_acer_cards=_clamped_int(raw.get("max_concurrent_acer_cards"), 1, 0, 2),
        probe_ttl_seconds=_clamped_int(raw.get("probe_ttl_seconds"), 60, 1, 3600),
        probe_backoff_max_seconds=_clamped_int(raw.get("probe_backoff_max_seconds"), 600, 1, 86400),
        probe_timeout_seconds=_clamped_seconds(raw.get("probe_timeout_seconds"), 4.0, 0.5, 60.0),
        min_mem_available_mb=_clamped_int(raw.get("min_mem_available_mb"), 1024, 0, 1_000_000),
        ssh_profile=_non_empty_str(raw.get("ssh_profile"), _DEFAULT_SSH_PROFILE),
        state_file=_non_empty_str(raw.get("state_file"), _DEFAULT_STATE_FILE),
        require_marker=_strict_bool(raw.get("require_marker"), True),
        pi_first=_strict_bool(raw.get("pi_first"), True),
        endpoint_order=_parse_endpoint_order(raw.get("endpoint_order"), lan_host),
        lan_host=lan_host,
        lan_port=_clamped_int(raw.get("lan_port"), 22, 1, 65535),
        lan_connect_timeout_seconds=_clamped_seconds(
            raw.get("lan_connect_timeout_seconds"), 2.0, 0.5, 10.0),
        tunnel_connect_timeout_seconds=_clamped_seconds(
            raw.get("tunnel_connect_timeout_seconds"), 4.0, 0.5, 10.0),
        acer_min_mem_available_mb=_clamped_int(raw.get("acer_min_mem_available_mb"), 1536, 0, 6144),
        acer_max_load_per_core=_clamped_seconds(raw.get("acer_max_load_per_core"), 1.0, 0.0, 8.0),
        admission_lock=_strict_bool(raw.get("admission_lock"), True),
        acer_ssh_slice=_strict_bool(raw.get("acer_ssh_slice"), False),
        acer_memory_mb=_clamped_int(raw.get("acer_memory_mb"), 3072, 512, 3584),
        acer_cpu_quota=_clamped_int(raw.get("acer_cpu_quota"), 150, 25, 400),
        acer_tasks_max=_clamped_int(raw.get("acer_tasks_max"), 256, 32, 512),
        lease_ttl_seconds=_clamped_int(raw.get("lease_ttl_seconds"), 14400, 600, 86400),
        lease_file=_non_empty_str(raw.get("lease_file"), _DEFAULT_LEASE_FILE),
    )


# ---------------------------------------------------------------------------
# Eligibility (fail-safe default-deny opt-in)
# ---------------------------------------------------------------------------


def _task_field(task: Any, name: str) -> Any:
    if isinstance(task, Mapping):
        return task.get(name)
    try:
        return task[name]
    except (KeyError, IndexError, TypeError):
        return getattr(task, name, None)


def body_has_local_marker(body: Any) -> bool:
    """True when *body* carries the operator-only ``ACER-LOCAL: yes`` unpin line."""
    if not isinstance(body, str):
        return False
    return any(line.strip() == _MARKER_LOCAL for line in body.splitlines())


def _body_opt_in(body: str) -> tuple[str, str]:
    """Return ``(opt_in, unrecognized)`` from the card body's ``ACER-ELIGIBLE:`` lines.

    ``opt_in`` is ``yes``/``remote``/``worktree`` for an exact marker line (the first one
    wins), else ``""``. ``unrecognized`` is the first non-matching ``ACER-ELIGIBLE:`` suffix
    so the refusal names a typo without ever treating it as an opt-in.
    """
    opt_in = ""
    unrecognized = ""
    for line in body.splitlines():
        stripped = line.strip()
        matched = _OPT_IN_MARKERS.get(stripped)
        if matched is not None:
            if not opt_in:
                opt_in = matched
            continue
        if stripped.startswith(_MARKER_PREFIX) and not unrecognized:
            unrecognized = stripped[len(_MARKER_PREFIX):].strip()[:40] or "<empty>"
    return opt_in, unrecognized


def _home_path_is_allowed(raw: str, allowed_norm: set[str]) -> bool:
    text = raw.rstrip(".,;:)]}" + "\\" + "\"'")
    if not text:
        return True
    expanded = "/home/juozas/" + text[2:] if text.startswith("~") and text[1:2] == "/" else text
    norm = posixpath.normpath(expanded)
    for base in allowed_norm:
        if norm == base or norm.startswith(base.rstrip("/") + "/"):
            return True
    return False


@dataclass(frozen=True)
class AcerEligibility:
    """Side-effect-free eligibility verdict for one durable task row."""

    eligible: bool
    reason: str = ""
    opt_in: str = ""


def _worktree_remote_mappable(task: Any, *, cfg: AcerOverflowConfig, board: Optional[str]) -> bool:
    """True only when the worktree workspace maps onto the validated Acer remote root."""
    ws_path = _task_field(task, "workspace_path")
    if not isinstance(ws_path, str) or not ws_path.strip():
        return False
    validation = validate_acer_worker_scope(cfg.ssh_profile)
    if not validation.ok or validation.settings is None:
        return False
    try:
        from hermes_cli import kanban_db as _kb
        from terminal_backends.config import map_ssh_remote_workspace

        local_root = str(_kb.workspaces_root(board=board))
    except Exception:  # health: allow BLE001 -- an unreadable root is a failed mapping, never eligible
        return False
    return map_ssh_remote_workspace(
        ws_path.strip(), remote_root=validation.settings.remote_workspace_root, local_root=local_root,
    ) is not None


def acer_overflow_eligibility(
    task: Any, *, cfg: AcerOverflowConfig, board: Optional[str] = None,
) -> AcerEligibility:
    """All §12.3 predicates plus the explicit opt-in markers; names the first refusal.

    ``ACER-ELIGIBLE: yes`` keeps the plain scratch-card gate. ``ACER-ELIGIBLE: remote`` is an
    explicit opt-in for a scratch card whose prose may cite read-only repo/wiki paths (host and
    secret tokens in :data:`_HARD_DENY_TOKENS` still refuse). ``ACER-ELIGIBLE: worktree`` is the
    remote-sync worktree opt-in: eligible only when the worktree workspace maps onto the Acer
    remote root. ``ACER-LOCAL: yes`` always wins, and no marker can add a role,
    ``require_marker`` itself, or lift the hard deny list.
    """
    assignee = _task_field(task, "assignee")
    if not isinstance(assignee, str) or assignee not in cfg.roles or assignee not in _ALLOWED_ROLES:
        return AcerEligibility(False, "role-not-allowed")
    body = _task_field(task, "body")
    if not isinstance(body, str):
        return AcerEligibility(False, "body-missing")
    opt_in, unrecognized = _body_opt_in(body)
    # ``require_marker: false`` skips only this check; a present opt-in marker still widens
    # what the author may assert (remote/worktree), never the hard deny gates.
    if cfg.require_marker and not opt_in:
        reason = f"marker-unrecognized:{unrecognized}" if unrecognized else "marker-missing"
        return AcerEligibility(False, reason[:80])
    if body_has_local_marker(body):
        return AcerEligibility(False, "local-marker", opt_in)
    kind = _task_field(task, "workspace_kind")
    if kind != "scratch":
        if kind == "worktree" and opt_in == "worktree":
            if not _worktree_remote_mappable(task, cfg=cfg, board=board):
                return AcerEligibility(False, "worktree-not-remotely-mappable", opt_in)
        else:
            return AcerEligibility(False, "workspace-not-scratch", opt_in)
    relaxed = opt_in in ("remote", "worktree")
    for token in (_HARD_DENY_TOKENS if relaxed else _DENY_TOKENS):
        if token in body:
            return AcerEligibility(False, f"deny-token:{token}"[:120], opt_in)
    allowed: set[str] = set()
    task_id = _task_field(task, "id")
    if isinstance(task_id, str) and task_id:
        try:
            from hermes_cli import kanban_db as _kb

            allowed.add(posixpath.normpath(str(_kb.workspaces_root(board=board) / task_id)))
        except Exception:  # health: allow BLE001 -- an unresolvable root just narrows the allow set
            _LOG.debug("acer eligibility: kanban root unresolvable for %s; allow set unchanged",
                       task_id, exc_info=True)
    ws_path = _task_field(task, "workspace_path")
    if isinstance(ws_path, str) and ws_path.strip():
        allowed.add(posixpath.normpath(ws_path.strip()))
    if relaxed:
        allowed.update(posixpath.normpath(root) for root in _REPO_READONLY_ROOTS)
    for match in _HOME_PATH_RE.finditer(body):
        if not _home_path_is_allowed(match.group(0), allowed):
            return AcerEligibility(False, f"foreign-home-path:{match.group(0)}"[:120], opt_in)
    return AcerEligibility(True, "", opt_in)


def acer_overflow_eligible(task: Any, *, cfg: AcerOverflowConfig, board: Optional[str] = None) -> bool:
    """Boolean wrapper over :func:`acer_overflow_eligibility` (existing callers)."""
    return acer_overflow_eligibility(task, cfg=cfg, board=board).eligible


# ---------------------------------------------------------------------------
# Availability cache + one bounded probe
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AcerAvailability:
    """Cached availability row (schema 2) persisted as 0600 JSON.

    ``endpoint`` is the endpoint *name* (``lan``/``tunnel``) that answered, with the ``host`` and
    ``port`` it answered on; the capacity sample fields are what the probe reported (design §3.1).
    A Stage 3 file (``schema`` absent) loads with the sample defaults and empty host/port, so no
    file migration is needed.
    """

    available: bool
    checked_at: int
    expires_at: int
    endpoint: str = ""
    reason: str = ""
    disarmed: bool = False
    failures: int = 0
    host: str = ""
    port: int = 0
    mem_avail_mb: int = 0
    load1: float = 0.0
    nproc: int = 0
    admission_lock_free: bool = False
    slice_present: bool = False
    bus_present: bool = False
    schema: int = _AVAILABILITY_SCHEMA

    def as_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "checked_at": self.checked_at,
            "expires_at": self.expires_at,
            "endpoint": self.endpoint,
            "reason": self.reason,
            "disarmed": self.disarmed,
            "failures": self.failures,
            "host": self.host,
            "port": self.port,
            "mem_avail_mb": self.mem_avail_mb,
            "load1": self.load1,
            "nproc": self.nproc,
            "admission_lock_free": self.admission_lock_free,
            "slice_present": self.slice_present,
            "bus_present": self.bus_present,
            "schema": self.schema,
        }


def _expand_home(path_str: str) -> Path:
    """Expand ``~`` against :func:`Path.home` (the test seam), never ``$HOME``."""
    if path_str == "~":
        return Path.home()
    if path_str.startswith("~/"):
        return Path.home() / path_str[2:]
    return Path(path_str)


def _state_path(cfg: AcerOverflowConfig) -> Path:
    return _expand_home(cfg.state_file)


def _lock_path(cfg: AcerOverflowConfig) -> Path:
    state = _state_path(cfg)
    return state.with_name("availability.lock")


def _read_json(path: Path) -> Any:
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except OSError:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def _ensure_dir_0700(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _write_json_0600(path: Path, payload: Any) -> None:
    """Atomic 0600 write inside a 0700 dir (tmp + ``os.replace``)."""
    _ensure_dir_0700(path.parent)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            json.dump(payload, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _write_state(cfg: AcerOverflowConfig, state: AcerAvailability) -> None:
    """Atomic 0600 write inside a 0700 dir (tmp + ``os.replace``)."""
    _write_json_0600(_state_path(cfg), state.as_dict())


def _state_from_dict(raw: Any) -> Optional[AcerAvailability]:
    if not isinstance(raw, dict):
        return None
    try:
        checked_at = int(raw.get("checked_at") or 0)
        expires_at = int(raw.get("expires_at") or 0)
        failures = int(raw.get("failures") or 0)
        port = int(raw.get("port") or 0)
        mem_avail_mb = int(raw.get("mem_avail_mb") or 0)
        nproc = int(raw.get("nproc") or 0)
        load1 = float(raw.get("load1") or 0.0)
        schema = int(raw.get("schema") or 1)
    except (TypeError, ValueError):
        return None
    if load1 != load1:  # NaN
        load1 = 0.0
    return AcerAvailability(
        available=raw.get("available") is True,
        checked_at=checked_at,
        expires_at=expires_at,
        endpoint=str(raw.get("endpoint") or ""),
        reason=str(raw.get("reason") or "")[:200],
        disarmed=raw.get("disarmed") is True,
        failures=max(0, failures),
        host=str(raw.get("host") or ""),
        port=max(0, min(65535, port)),
        mem_avail_mb=max(0, mem_avail_mb),
        load1=max(0.0, load1),
        nproc=max(0, nproc),
        admission_lock_free=raw.get("admission_lock_free") is True,
        slice_present=raw.get("slice_present") is True,
        bus_present=raw.get("bus_present") is True,
        schema=schema,
    )


def read_availability(cfg: AcerOverflowConfig, *, now: Optional[int] = None) -> Optional[AcerAvailability]:
    """Read the cached availability state; ``None`` when absent/unreadable."""
    return _state_from_dict(_read_json(_state_path(cfg)))


def _loaner_state_disarmed() -> bool:
    raw = _read_json(_expand_home(_LOANER_STATE_FILE))
    return isinstance(raw, dict) and raw.get("disarmed") is True


def _endpoint_from_host(host: str) -> str:
    return "tunnel" if host.strip() in {"127.0.0.1", "localhost", "::1"} else "lan"


@dataclass(frozen=True)
class AcerEndpoint:
    """One Acer SSH target the probe, preflight and worker can pin (design §2.1)."""

    name: str
    host: str
    port: int
    user: str = ""
    connect_timeout: float = 2.0


def _build_endpoints(cfg: AcerOverflowConfig, settings: Any) -> list[AcerEndpoint]:
    """The ordered endpoint candidates for this config and validated ``acer-worker`` settings."""
    candidates = {
        "lan": AcerEndpoint(
            name="lan", host=cfg.lan_host, port=cfg.lan_port, user=settings.user,
            connect_timeout=cfg.lan_connect_timeout_seconds,
        ),
        "tunnel": AcerEndpoint(
            name="tunnel", host=settings.host, port=settings.port, user=settings.user,
            connect_timeout=cfg.tunnel_connect_timeout_seconds,
        ),
    }
    ordered = [candidates[name] for name in cfg.endpoint_order if name in candidates and candidates[name].host]
    return ordered or [candidates["tunnel"]]


# One read-only ssh: the marker plus the six-field capacity sample (design §3.1).  No sudo, no
# writes; the non-blocking ``flock`` probe is released inside the same command.
_PROBE_COMMAND = (
    'printf "ACER_SSH_OK mem_avail_mb=%s load1=%s nproc=%s lock_free=%s slice_present=%s bus_present=%s\\n" '
    '"$(awk \'$1=="MemAvailable:"{print int($2/1024)}\' /proc/meminfo)" '
    '"$(cut -d\' \' -f1 /proc/loadavg)" '
    '"$(nproc)" '
    '"$(flock -x -n ' + _LOCK_ADMISSION + ' true >/dev/null 2>&1 && echo 1 || echo 0)" '
    '"$(test -f /etc/systemd/user/acer-ssh.slice && echo 1 || echo 0)" '
    '"$(test -S /run/user/1001/bus && echo 1 || echo 0)"'
)


def _probe_argv(settings: Any, endpoint: AcerEndpoint) -> list[str]:
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", f"ConnectTimeout={endpoint.connect_timeout:g}",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
    ]
    if endpoint.port and endpoint.port != 22:
        cmd += ["-p", str(endpoint.port)]
    if settings.key:
        cmd += ["-i", settings.key]
    cmd += ["--", f"{endpoint.user or settings.user}@{endpoint.host}", _PROBE_COMMAND]
    return cmd


def _parse_probe_stdout(stdout: str) -> Optional[dict[str, str]]:
    """The ``key=value`` fields on the ``ACER_SSH_OK`` line, or ``None`` when absent."""
    for line in (stdout or "").splitlines():
        if "ACER_SSH_OK" not in line:
            continue
        fields: dict[str, str] = {}
        for token in line.split()[1:]:
            if "=" in token:
                key, _, value = token.partition("=")
                fields[key] = value
        return fields
    return None


def _sample_from_fields(fields: Mapping[str, str]) -> dict[str, Any]:
    """Coerce the probe sample fields; a missing/garbled field reads as its fail-closed zero."""

    def _int(name: str) -> int:
        try:
            return max(0, int(fields.get(name) or 0))
        except (TypeError, ValueError):
            return 0

    def _float(name: str) -> float:
        try:
            value = float(fields.get(name) or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return 0.0 if value != value else max(0.0, value)

    return {
        "mem_avail_mb": _int("mem_avail_mb"),
        "load1": _float("load1"),
        "nproc": _int("nproc"),
        "admission_lock_free": fields.get("lock_free") == "1",
        "slice_present": fields.get("slice_present") == "1",
        "bus_present": fields.get("bus_present") == "1",
    }


def _attempt_reason(
    returncode: Optional[int], stdout: str, stderr: str, *, timed_out: bool, error: str,
) -> str:
    if timed_out:
        return "probe-timeout"
    if error:
        return error
    text = (stderr or stdout or "").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if returncode == 255 and _UNREACHABLE_PROBE_RE.search(text):
        return "unreachable"
    return (lines[-1] if lines else f"probe-rc-{returncode}")[:120]


def _backoff_ttl(cfg: AcerOverflowConfig, failures: int) -> int:
    exponent = max(0, failures - 1)
    try:
        ttl = cfg.probe_ttl_seconds * (2 ** min(exponent, 20))
    except OverflowError:
        ttl = cfg.probe_backoff_max_seconds
    return int(min(cfg.probe_backoff_max_seconds, ttl))


def _fenced_probe(cfg: AcerOverflowConfig, *, now: int) -> Optional[AcerAvailability]:
    """Run one bounded probe; ``None`` when another process holds the single-flight lock."""
    try:
        import fcntl
    except ImportError:  # non-POSIX: no advisory lock; the dispatcher holds its own tick lock
        fcntl = None

    lock_file = _lock_path(cfg)
    _ensure_dir_0700(lock_file.parent)
    fd = os.open(str(lock_file), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if fcntl is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return None
        try:
            cached = read_availability(cfg, now=now)
            if cached is not None and cached.expires_at > now:
                return cached
            return _run_probe(cfg, now=now, cached=cached)
        finally:
            if fcntl is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
    finally:
        os.close(fd)


def _run_probe(
    cfg: AcerOverflowConfig, *, now: int, cached: Optional[AcerAvailability],
) -> AcerAvailability:
    validation = validate_acer_worker_scope(cfg.ssh_profile)
    if not validation.ok or validation.settings is None:
        ttl = cfg.probe_backoff_max_seconds
        state = AcerAvailability(
            available=False, checked_at=now, expires_at=now + ttl,
            endpoint="", reason=f"misconfigured:{validation.reason}"[:200], disarmed=False,
            failures=(cached.failures if cached else 0) + 1,
        )
        _write_state(cfg, state)
        return state
    settings = validation.settings
    attempt_reasons: list[str] = []
    for endpoint in _build_endpoints(cfg, settings):
        argv = _probe_argv(settings, endpoint)
        stdout = stderr = ""
        returncode: Optional[int] = None
        timed_out = False
        error = ""
        try:
            proc = subprocess.run(
                argv, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=cfg.probe_timeout_seconds, stdin=subprocess.DEVNULL, check=False,
            )
            returncode, stdout, stderr = proc.returncode, proc.stdout or "", proc.stderr or ""
        except subprocess.TimeoutExpired:
            timed_out = True
        except OSError as exc:
            error = f"probe-launch-failed: {exc}"
        fields = _parse_probe_stdout(stdout) if returncode == 0 else None
        if fields is not None:
            state = AcerAvailability(
                available=True, checked_at=now, expires_at=now + cfg.probe_ttl_seconds,
                endpoint=endpoint.name, reason=",".join(attempt_reasons)[:200], disarmed=False,
                failures=0, host=endpoint.host, port=endpoint.port,
                **_sample_from_fields(fields),
            )
            _write_state(cfg, state)
            return state
        if returncode == 69 or "disarmed" in (stderr or "").lower():
            # Disarmed is host-wide: stop here, the second endpoint would say the same.
            state = AcerAvailability(
                available=False, checked_at=now, expires_at=now + cfg.probe_backoff_max_seconds,
                endpoint=endpoint.name, reason="disarmed", disarmed=True, failures=0,
                host=endpoint.host, port=endpoint.port,
            )
            _write_state(cfg, state)
            return state
        attempt_reasons.append(f"{endpoint.name}:{_attempt_reason(returncode, stdout, stderr, timed_out=timed_out, error=error)}")
    failures = (cached.failures if cached else 0) + 1
    state = AcerAvailability(
        available=False, checked_at=now, expires_at=now + _backoff_ttl(cfg, failures),
        endpoint="", reason=",".join(attempt_reasons)[:200], disarmed=False, failures=failures,
    )
    _write_state(cfg, state)
    return state


def refresh_availability(cfg: AcerOverflowConfig, *, now: Optional[int] = None) -> AcerAvailability:
    """Return the cached availability, refreshing it when expired (single-flight probe)."""
    now = int(time.time()) if now is None else int(now)
    if _loaner_state_disarmed():
        state = AcerAvailability(
            available=False, checked_at=now, expires_at=now + cfg.probe_backoff_max_seconds,
            endpoint="", reason="loaner-disarmed-state", disarmed=True, failures=0,
        )
        _write_state(cfg, state)
        return state
    cached = read_availability(cfg, now=now)
    if cached is not None and cached.expires_at > now:
        return cached
    probed = _fenced_probe(cfg, now=now)
    if probed is not None:
        return probed
    # Another process is probing: use whatever cache exists; otherwise unavailable this tick.
    return cached if cached is not None else AcerAvailability(
        available=False, checked_at=now, expires_at=now, endpoint="",
        reason="probe-in-flight", disarmed=False,
    )


# ---------------------------------------------------------------------------
# ``acer-worker`` scope validation (fail-closed)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AcerScopeValidation:
    ok: bool
    profile_name: str
    profile_home: Optional[str] = None
    settings: Any = None
    scope: Optional[dict[str, str]] = None
    reason: str = ""


def _env_passthrough_configured(profile_home: Path) -> Optional[list[Any]]:
    """The profile's ``terminal.env_passthrough`` (+ managed overlay); ``None`` if unreadable."""
    from hermes_cli import managed_scope
    from hermes_cli.config_backend import config_exists, read_config_doc_readonly

    config_path = profile_home / "config.yaml"
    raw_terminal: Any = None
    if config_exists(config_path):
        try:
            doc = read_config_doc_readonly(config_path)
        except Exception:  # health: allow BLE001 -- an unparseable profile config is a failed validation
            return None
        if doc is not None and not isinstance(doc, dict):
            return None
        raw_terminal = doc.get("terminal") if isinstance(doc, dict) else None
    profile_passthrough = raw_terminal.get("env_passthrough") if isinstance(raw_terminal, dict) else None
    if isinstance(profile_passthrough, (list, tuple)) and list(profile_passthrough):
        return list(profile_passthrough)
    if profile_passthrough not in (None, [], ()):
        return [profile_passthrough]
    try:
        managed = managed_scope.load_managed_config() or {}
    except Exception:  # health: allow BLE001 -- managed overlay is optional; absence means no pins
        managed = {}
    managed_terminal = managed.get("terminal") if isinstance(managed, Mapping) else None
    managed_passthrough = managed_terminal.get("env_passthrough") if isinstance(managed_terminal, Mapping) else None
    if isinstance(managed_passthrough, (list, tuple)) and list(managed_passthrough):
        return list(managed_passthrough)
    if managed_passthrough not in (None, [], ()):
        return [managed_passthrough]
    return []


def validate_acer_worker_scope(profile_name: Optional[str] = None) -> AcerScopeValidation:
    """Validate the single SSH settings source fail-closed (spec §12.8)."""
    name = (profile_name or _DEFAULT_SSH_PROFILE).strip() or _DEFAULT_SSH_PROFILE
    from hermes_cli.profiles import resolve_profile_env

    try:
        home = resolve_profile_env(name)
    except (FileNotFoundError, ValueError) as exc:
        return AcerScopeValidation(False, name, reason=f"profile-missing: {exc}")
    profile_home = Path(home)
    from terminal_backends.terminal_scope import build_profile_terminal_scope

    try:
        scope = build_profile_terminal_scope(profile_home)
    except Exception as exc:  # health: allow BLE001 -- unreadable policy is a refused validation
        return AcerScopeValidation(False, name, str(profile_home), reason=f"terminal-scope-unavailable: {exc}")
    from hermes_cli.kanban_ssh_preflight import ssh_profile_settings

    try:
        settings = ssh_profile_settings(profile_home)
    except ValueError as exc:
        return AcerScopeValidation(False, name, str(profile_home), None, scope, f"invalid-ssh-port: {exc}")
    if settings is None:
        return AcerScopeValidation(False, name, str(profile_home), None, scope, "backend-not-ssh")
    if not settings.host or not settings.user:
        return AcerScopeValidation(False, name, str(profile_home), settings, scope, "ssh-host-or-user-missing")
    if settings.sync_files is not False:
        return AcerScopeValidation(False, name, str(profile_home), settings, scope, "ssh-sync-files-enabled")
    if settings.passthrough_env is not False:
        return AcerScopeValidation(False, name, str(profile_home), settings, scope, "ssh-passthrough-env-enabled")
    passthrough = _env_passthrough_configured(profile_home)
    if passthrough is None:
        return AcerScopeValidation(False, name, str(profile_home), settings, scope, "profile-config-unreadable")
    if passthrough:
        return AcerScopeValidation(False, name, str(profile_home), settings, scope, "env-passthrough-set")
    root = settings.remote_workspace_root
    if not root or not root.startswith("/") or root == "/" or ".." in root.split("/"):
        return AcerScopeValidation(False, name, str(profile_home), settings, scope, "invalid-remote-root")
    key = settings.key
    if not key:
        return AcerScopeValidation(False, name, str(profile_home), settings, scope, "ssh-key-missing")
    key_path = _expand_home(key)
    try:
        info = key_path.stat()
    except OSError:
        return AcerScopeValidation(False, name, str(profile_home), settings, scope, "ssh-key-missing")
    if not key_path.is_file() or (info.st_mode & 0o777) != 0o600:
        return AcerScopeValidation(False, name, str(profile_home), settings, scope, "ssh-key-mode")
    return AcerScopeValidation(True, name, str(profile_home), settings, scope, "")


def _cached_endpoint(cfg: AcerOverflowConfig, settings: Any) -> Optional[AcerEndpoint]:
    """The endpoint the last probe cached (schema 2); ``None`` for a Stage 3 cache."""
    cached = read_availability(cfg)
    if cached is None or not cached.host or cached.port <= 0:
        return None
    name = cached.endpoint if cached.endpoint in _ENDPOINTS else _endpoint_from_host(cached.host)
    timeout = cfg.lan_connect_timeout_seconds if name == "lan" else cfg.tunnel_connect_timeout_seconds
    return AcerEndpoint(
        name=name, host=cached.host, port=cached.port, user=settings.user, connect_timeout=timeout,
    )


def run_overflow_preflight(
    cfg: AcerOverflowConfig, *, workspace: str, board: Optional[str] = None,
):
    """Per-card preflight against the cached endpoint of the validated ``acer-worker`` profile.

    Returns ``(SshPreflightResult, AcerEndpoint | None)``; the endpoint carries the host/port/user
    the probe pinned so the spawn event and worker policy name the same target (design §2.3).
    """
    validation = validate_acer_worker_scope(cfg.ssh_profile)
    if not validation.ok or validation.profile_home is None or validation.settings is None:
        from hermes_cli.kanban_ssh_preflight import SshPreflightResult

        return SshPreflightResult(status="error", reason=f"acer-worker scope invalid: {validation.reason}"), None
    from hermes_cli.kanban_ssh_preflight import run_ssh_preflight

    settings = validation.settings
    endpoint = _cached_endpoint(cfg, settings)
    override = None
    if endpoint is not None:
        override = replace(settings, host=endpoint.host, port=endpoint.port)
    result = run_ssh_preflight(
        validation.profile_home, workspace=workspace, board=board,
        settings_override=override,
        connect_timeout=endpoint.connect_timeout if endpoint is not None else None,
    )
    if result is None:
        from hermes_cli.kanban_ssh_preflight import SshPreflightResult

        return SshPreflightResult(
            status="error", reason="acer-worker profile is not an ssh profile with a remote root"
        ), None
    return result, endpoint


# ---------------------------------------------------------------------------
# Budget plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AcerOverflowPlan:
    """Overflow contribution for this tick (all zeros unless every gate passes)."""

    enabled: bool = False
    available: bool = False
    global_extra: int = 0
    per_profile_extra: int = 0
    routed_limit: int = 0
    routed_running: int = 0
    routed_headroom: int = 0
    base_remaining: int = 0
    total_room_over_base: int = 0
    overflow_room: int = 0
    reason: str = ""


def count_routed_running(conn: Any) -> int:
    """Running tasks whose current run holds an ``acer_overflow_spawn`` event."""
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM tasks t WHERE t.status = 'running' "
            "AND t.current_run_id IS NOT NULL AND EXISTS ("
            "SELECT 1 FROM task_events e WHERE e.task_id = t.id "
            "AND e.run_id = t.current_run_id AND e.kind = 'acer_overflow_spawn')"
        ).fetchone()
    except Exception:  # health: allow BLE001 -- a diagnostic count must not break the base tick
        return 0
    return int(row[0]) if row and row[0] is not None else 0


def count_routed_by_assignee(conn: Any) -> dict[str, int]:
    """Running tasks per assignee whose current run holds an ``acer_overflow_spawn`` event."""
    try:
        rows = conn.execute(
            "SELECT t.assignee AS assignee, COUNT(*) AS n FROM tasks t WHERE t.status = 'running' "
            "AND t.current_run_id IS NOT NULL AND t.assignee IS NOT NULL AND EXISTS ("
            "SELECT 1 FROM task_events e WHERE e.task_id = t.id "
            "AND e.run_id = t.current_run_id AND e.kind = 'acer_overflow_spawn') "
            "GROUP BY t.assignee"
        ).fetchall()
    except Exception:  # health: allow BLE001 -- a diagnostic count must not break the base tick
        return {}
    return {str(row[0]): int(row[1]) for row in rows}


def effective_routed_limit(cfg: AcerOverflowConfig) -> int:
    """``routed_limit`` clamp (design §3.4): 2 needs the slice AND no exclusive admission lock."""
    limit = min(
        cfg.max_concurrent_acer_cards,
        1 if cfg.admission_lock else 2,
        2 if cfg.acer_ssh_slice else 1,
    )
    if limit < cfg.max_concurrent_acer_cards:
        key = f"routed-limit:{cfg.max_concurrent_acer_cards}:{limit}"
        if key not in _WARNED_MISCONFIG:
            _WARNED_MISCONFIG.add(key)
            _LOG.warning(
                "kanban acer_overflow: max_concurrent_acer_cards=%d clamped to %d "
                "(admission_lock=%s acer_ssh_slice=%s)",
                cfg.max_concurrent_acer_cards, limit, cfg.admission_lock, cfg.acer_ssh_slice,
            )
    return limit


def capacity_gate_reason(cfg: AcerOverflowConfig, avail: AcerAvailability) -> str:
    """Acer-side capacity / slice gates from a finished probe sample (design §3.1); ``""`` = pass."""
    if cfg.acer_min_mem_available_mb > 0 and avail.mem_avail_mb < cfg.acer_min_mem_available_mb:
        return "acer-low-mem"
    if cfg.acer_max_load_per_core > 0.0:
        if avail.load1 / max(1, avail.nproc) > cfg.acer_max_load_per_core:
            return "acer-load-high"
    if cfg.admission_lock and not avail.admission_lock_free:
        return "admission-lock-busy"
    if cfg.acer_ssh_slice and not avail.slice_present:
        return "slice-missing"
    if cfg.acer_ssh_slice and not avail.bus_present:
        return "bus-missing"
    return ""


@dataclass(frozen=True)
class AcerRowRoute:
    """Per-row routing decision for one ready/review candidate (design §1.2)."""

    route: bool = False
    profile_local_run: int = 0
    pin_defer_reason: str = ""


@dataclass
class AcerOverflowTick:
    """Per-tick dynamic Acer overflow state (``None`` for dry-run/custom spawn)."""

    cfg: AcerOverflowConfig
    explicit_base: bool = False
    plan: Optional[AcerOverflowPlan] = None
    base_left: Optional[int] = None
    routed_left: int = 0
    routed_by_assignee: dict[str, int] = field(default_factory=dict)
    base_capped: bool = False


def overflow_workspace_path(conn: Any, task_id: str, board: Optional[str] = None) -> Path:
    """Pi-local shadow path a scratch card will use (same rule as ``resolve_workspace``)."""
    from hermes_cli import kanban_db as _kb

    row = conn.execute(
        "SELECT workspace_path FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    if row is not None and isinstance(row["workspace_path"], str) and row["workspace_path"].strip():
        return Path(row["workspace_path"]).expanduser()
    return _kb.workspaces_root(board=board) / task_id


def decide_row_route(
    *,
    cfg: AcerOverflowConfig,
    plan: Optional[AcerOverflowPlan],
    routed_left: int,
    routed_by_assignee: Mapping[str, int],
    base_left: Optional[int],
    per_profile_cap: Optional[int],
    profile_running: Mapping[str, int],
    assignee: str,
    eligible: bool,
    pinned: bool,
) -> AcerRowRoute:
    """Pure pi-first routing decision; the dispatcher performs every side effect.

    A pinned row keeps the Stage 3 "Acer-only, else defer" rule; the dispatcher only computes
    ``pinned`` while overflow is enabled, so the documented rollback switch releases a
    previously routed card back to normal local dispatch.  A candidate row routes only
    when a routed slot is free globally AND for its assignee, and under ``pi_first`` only when it
    has no local room (Pi base full or its assignee's Pi-local count at the per-profile cap).
    ``profile_local_run`` is the Pi-local count: routed cards are subtracted from the DB count.
    """
    active = bool(plan is not None and plan.available)
    routed_here = routed_by_assignee.get(assignee, 0)
    local_run = max(0, profile_running.get(assignee, 0) - routed_here) if cfg.pi_first else int(
        profile_running.get(assignee, 0)
    )
    routed_left_for_profile = max(0, cfg.per_profile_slots - routed_here)
    decision = AcerRowRoute(profile_local_run=local_run)
    if pinned:
        if eligible and active and routed_left > 0:
            return replace(decision, route=True)
        if not eligible:
            reason = "ineligible"
        elif not active:
            reason = plan.reason if plan is not None and plan.reason in GATE_REASONS else "unavailable"
        else:
            reason = "routed-cap"
        return replace(decision, pin_defer_reason=reason)
    if not (eligible and active and routed_left > 0 and routed_left_for_profile > 0):
        return decision
    local_room = bool(
        base_left is not None and base_left > 0
        and (per_profile_cap is None or local_run < per_profile_cap)
    )
    return replace(decision, route=(not cfg.pi_first) or (not local_room))


def plan_acer_overflow(
    conn: Any,
    *,
    cfg: AcerOverflowConfig,
    base_global: Optional[int],
    explicit_base: bool,
    running_total: int,
    pressure: str,
    sample: Mapping[str, Any],
    now: Optional[int] = None,
) -> AcerOverflowPlan:
    """Compute the overflow plan for one tick (spec §12.5).  Disabled is all zeros."""
    if not cfg.enabled:
        return AcerOverflowPlan(reason="disabled")
    if not explicit_base or base_global is None or base_global <= 0:
        return AcerOverflowPlan(reason="base-not-explicit")
    if pressure in ("elevated", "critical"):
        return AcerOverflowPlan(reason=f"memory-pressure:{pressure}")
    mem_avail = sample.get("mem_available_kib") if isinstance(sample, Mapping) else None
    if isinstance(mem_avail, bool) or not isinstance(mem_avail, int):
        return AcerOverflowPlan(reason="memory-unknown")
    if mem_avail < cfg.min_mem_available_mb * 1024:
        return AcerOverflowPlan(reason="memory-low")
    validation = validate_acer_worker_scope(cfg.ssh_profile)
    if not validation.ok:
        key = f"{cfg.ssh_profile}:{validation.reason}"
        if key not in _WARNED_MISCONFIG:
            _WARNED_MISCONFIG.add(key)
            _LOG.warning(
                "kanban acer_overflow: ssh_profile %r invalid (%s); overflow disabled",
                cfg.ssh_profile, validation.reason,
            )
        return AcerOverflowPlan(reason=f"misconfigured:{validation.reason}")
    now = int(time.time()) if now is None else int(now)
    avail = refresh_availability(cfg, now=now)
    is_available = bool(avail.available and avail.expires_at > now and not avail.disarmed)
    routed_running = count_routed_running(conn)
    routed_limit = effective_routed_limit(cfg)
    base_remaining = max(0, base_global - running_total)
    # Acer-side gates read the probe sample: a transient low-mem / high-load / busy-lock answer
    # blocks routing for the normal probe TTL without charging the probe failure counter.
    gate_reason = capacity_gate_reason(cfg, avail) if is_available else ""
    if not is_available or gate_reason:
        return AcerOverflowPlan(
            enabled=True, available=False, routed_limit=routed_limit,
            routed_running=routed_running, routed_headroom=0,
            base_remaining=base_remaining, total_room_over_base=0, overflow_room=0,
            reason=gate_reason or avail.reason or "unavailable",
        )
    global_extra = min(cfg.global_slots, routed_limit)
    # Pi-first: a routed spawn never raises the Pi-local per-profile cap (no per-profile extra).
    per_profile_extra = 0 if cfg.pi_first else min(cfg.per_profile_slots, global_extra)
    routed_headroom = max(0, routed_limit - routed_running)
    total_room_over_base = max(0, base_global + global_extra - running_total)
    overflow_room = min(routed_headroom, total_room_over_base) if global_extra > 0 else 0
    return AcerOverflowPlan(
        enabled=True, available=True, global_extra=global_extra,
        per_profile_extra=per_profile_extra, routed_limit=routed_limit,
        routed_running=routed_running, routed_headroom=routed_headroom,
        base_remaining=base_remaining, total_room_over_base=total_room_over_base,
        overflow_room=overflow_room, reason=avail.endpoint,
    )


# ---------------------------------------------------------------------------
# Run/event helpers (no secrets in events or state)
# ---------------------------------------------------------------------------


def has_prior_overflow_spawn(conn: Any, task_id: str) -> bool:
    """True when the card ever spawned under an ``acer_overflow_spawn`` event."""
    row = conn.execute(
        "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'acer_overflow_spawn' LIMIT 1",
        (task_id,),
    ).fetchone()
    return row is not None


def record_overflow_spawn(
    conn: Any,
    task_id: str,
    *,
    run_id: int,
    remote_workspace: str,
    host: str,
    port: int,
    user: str,
    ssh_profile: str,
    endpoint: str = "",
) -> None:
    """Write the run-scoped routing proof (and pinned-retry marker) before the spawn."""
    from hermes_cli import kanban_db as _kb

    payload = {
        "remote_workspace": str(remote_workspace),
        "host": str(host),
        "port": int(port),
        "user": str(user),
        "ssh_profile": str(ssh_profile),
        "endpoint": str(endpoint),
    }
    with _kb.write_txn(conn):
        _kb._append_event(conn, task_id, "acer_overflow_spawn", payload, run_id=run_id)


def record_overflow_deferred(conn: Any, task_id: str, *, reason: str) -> bool:
    """Record a non-failing deferral; skips a repeat only when nothing else happened since."""
    from hermes_cli import kanban_db as _kb

    payload = {"reason": str(reason)[:200]}
    with _kb.write_txn(conn):
        last = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY id DESC LIMIT 1",
            (task_id,),
        ).fetchone()
        if last is not None and last["kind"] == "acer_overflow_deferred":
            try:
                prior = json.loads(last["payload"] or "{}")
            except (TypeError, ValueError):
                prior = None
            if prior == payload:
                return False
        _kb._append_event(conn, task_id, "acer_overflow_deferred", payload, run_id=None)
    return True


# ---------------------------------------------------------------------------
# Admission lease (design §3.2): the exclusive Acer job lock, held per card
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AcerLeaseResult:
    """Outcome of one admission-lease acquire attempt."""

    acquired: bool
    token: str = ""
    reason: str = ""
    expires_at: int = 0


def lease_ledger_path(cfg: AcerOverflowConfig) -> Path:
    """Pi-side lease ledger (0600, atomic, next to ``availability.json``)."""
    return _expand_home(cfg.lease_file)


def read_leases(cfg: AcerOverflowConfig) -> dict[str, dict[str, Any]]:
    raw = _read_json(lease_ledger_path(cfg))
    if not isinstance(raw, dict):
        return {}
    return {
        task_id: dict(entry)
        for task_id, entry in raw.items()
        if isinstance(task_id, str) and task_id and isinstance(entry, dict)
    }


def _write_leases(cfg: AcerOverflowConfig, leases: Mapping[str, Any]) -> None:
    _write_json_0600(lease_ledger_path(cfg), dict(leases))


def effective_lease_ttl(cfg: AcerOverflowConfig, max_runtime_seconds: Optional[int] = None) -> int:
    """``max(lease_ttl_seconds, max_runtime_seconds + 300)`` clamped 600..86400 (design §3.2)."""
    ttl = cfg.lease_ttl_seconds
    if (isinstance(max_runtime_seconds, int) and not isinstance(max_runtime_seconds, bool)
            and max_runtime_seconds > 0):
        ttl = max(ttl, max_runtime_seconds + 300)
    return max(_LEASE_TTL_FLOOR, min(_LEASE_TTL_CEILING, ttl))


def lease_token(task_id: str, *, run_id: Optional[int] = None, now: Optional[int] = None) -> str:
    """Discoverable holder token: ``hermes-acr-<task_id>-<acquired_at>``.

    The lease is acquired before the claim (design §3.2), so the run id does not exist yet; the
    acquisition timestamp keeps the token unique and the claim stamps ``run_id`` on the ledger.
    """
    stamp = int(time.time() if now is None else now) if not isinstance(run_id, int) else run_id
    return f"{_LEASE_TOKEN_PREFIX}{task_id}-{stamp}"


def _lease_argv(settings: Any, *, host: str, port: int, command: str, connect_timeout: float) -> list[str]:
    argv = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", f"ConnectTimeout={connect_timeout:g}",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
    ]
    if port and port != 22:
        argv += ["-p", str(port)]
    if settings.key:
        argv += ["-i", settings.key]
    argv += ["--", f"{settings.user}@{host}", command]
    return argv


def _lease_ssh(
    settings: Any, *, host: str, port: int, command: str, connect_timeout: float,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        _lease_argv(settings, host=host, port=port, command=command, connect_timeout=connect_timeout),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=_LEASE_OP_TIMEOUT, stdin=subprocess.DEVNULL, check=False,
    )


def _acquire_command(token: str, ttl_seconds: int) -> str:
    """Hold the exclusive job lock + the shared idle-poweroff lock, then detach.

    The synchronous ``flock`` decides contention (``LEASE_BUSY``, rc 75) before anything is
    backgrounded; the detached ``sleep`` inherits both lock fds (8, 9) so the locks live until the
    TTL backstop exits or the dispatcher releases the holder by its ``exec -a`` token.
    """
    holder = f"exec -a {token} sleep {int(ttl_seconds)}"
    return (
        f"exec 8<{_LOCK_ADMISSION} || {{ echo LEASE_LOCK_MISSING; exit 74; }}; "
        f"flock -x -n -E {_LOCK_CONTENTION_EXIT} 8 || "
        f"{{ echo LEASE_BUSY; exit {_LOCK_CONTENTION_EXIT}; }}; "
        f"exec 9>>{_LOCK_SHARED} || {{ echo LEASE_SHARED_MISSING; exit 73; }}; "
        f"flock -s -n 9 || {{ echo LEASE_SHARED_BUSY; exit 76; }}; "
        f"nohup setsid bash -c '{holder}' <&- >/dev/null 2>&1 & echo \"LEASE_PID=$!\""
    )


def _release_command(token: str, pid: int = 0) -> str:
    """Kill the holder by pid and by its bracket-quoted token, then verify the lock is free.

    ``[h]ermes-acr-...`` matches the holder's cmdline but not this shell's own command line.
    """
    parts: list[str] = []
    if pid and pid > 0:
        parts.append(f"kill {pid} 2>/dev/null")
    if token:
        pattern = f"[{token[0]}]{token[1:]}"
        parts.append(f"pkill -f '{pattern}' >/dev/null 2>&1")
    verify = f"flock -x -n {_LOCK_ADMISSION} true >/dev/null 2>&1"
    parts.append(f"{{ {verify} && echo LEASE_RELEASED; }} || {{ sleep 0.3; {verify} && echo LEASE_RELEASED || echo LEASE_BUSY; }}")
    return "; ".join(parts)


def acquire_acer_lease(
    cfg: AcerOverflowConfig,
    *,
    task_id: str,
    endpoint: AcerEndpoint,
    max_runtime_seconds: Optional[int] = None,
    now: Optional[int] = None,
) -> AcerLeaseResult:
    """Take the exclusive Acer admission lock for one card (design §3.2)."""
    token = lease_token(task_id, now=now)
    if not cfg.admission_lock:
        return AcerLeaseResult(acquired=True, token="")
    validation = validate_acer_worker_scope(cfg.ssh_profile)
    if not validation.ok or validation.settings is None:
        return AcerLeaseResult(acquired=False, reason="lease-failed")
    acquired_at = int(time.time() if now is None else now)
    ttl = effective_lease_ttl(cfg, max_runtime_seconds)
    try:
        proc = _lease_ssh(
            validation.settings, host=endpoint.host, port=endpoint.port,
            command=_acquire_command(token, ttl), connect_timeout=endpoint.connect_timeout,
        )
    except (subprocess.TimeoutExpired, OSError):
        return AcerLeaseResult(acquired=False, reason="lease-failed")
    stdout = proc.stdout or ""
    if proc.returncode == _LOCK_CONTENTION_EXIT or "LEASE_BUSY" in stdout:
        return AcerLeaseResult(acquired=False, reason="admission-lock-busy")
    pid = 0
    for line in stdout.splitlines():
        if line.startswith("LEASE_PID="):
            try:
                pid = int(line.split("=", 1)[1].strip())
            except ValueError:
                pid = 0
    if proc.returncode != 0 or pid <= 0:
        return AcerLeaseResult(acquired=False, reason="lease-failed")
    expires_at = acquired_at + ttl
    leases = read_leases(cfg)
    leases[task_id] = {
        "run_id": None, "token": token, "endpoint": endpoint.name,
        "host": endpoint.host, "port": endpoint.port, "pid": pid,
        "acquired_at": acquired_at, "expires_at": expires_at,
    }
    _write_leases(cfg, leases)
    return AcerLeaseResult(acquired=True, token=token, expires_at=expires_at)


def record_lease_run(cfg: AcerOverflowConfig, *, task_id: str, token: str, run_id: int) -> None:
    """Stamp the claimed run id on a ledger entry acquired before the claim."""
    leases = read_leases(cfg)
    entry = leases.get(task_id)
    if not isinstance(entry, dict) or entry.get("token") != token:
        return
    entry["run_id"] = int(run_id)
    leases[task_id] = entry
    try:
        _write_leases(cfg, leases)
    except OSError:
        pass


def release_acer_lease(cfg: AcerOverflowConfig, *, task_id: str, token: Optional[str] = None) -> bool:
    """Release the Acer admission lease for *task_id* and drop its ledger entry.

    Best-effort and bounded: an unreachable Acer still drops the entry (the holder's TTL exits
    anyway).  Returns True when a ledger entry was removed.
    """
    leases = read_leases(cfg)
    entry = leases.get(task_id)
    if not isinstance(entry, dict):
        return False
    if token and entry.get("token") != token:
        return False
    entry_token = str(entry.get("token") or "")
    host = entry.get("host") if isinstance(entry.get("host"), str) else ""
    try:
        port = int(entry.get("port") or 0)
    except (TypeError, ValueError):
        port = 0
    pid = entry.get("pid") if isinstance(entry.get("pid"), int) else 0
    endpoint_name = entry.get("endpoint") if entry.get("endpoint") in _ENDPOINTS else "tunnel"
    leases.pop(task_id, None)
    try:
        _write_leases(cfg, leases)
    except OSError:
        pass
    if not entry_token or not cfg.admission_lock or not host:
        return True
    validation = validate_acer_worker_scope(cfg.ssh_profile)
    if not validation.ok or validation.settings is None:
        return True
    timeout = cfg.lan_connect_timeout_seconds if endpoint_name == "lan" else cfg.tunnel_connect_timeout_seconds
    try:
        _lease_ssh(
            validation.settings, host=host, port=port, command=_release_command(entry_token, pid),
            connect_timeout=timeout,
        )
    except (subprocess.TimeoutExpired, OSError):
        pass
    return True


def sweep_acer_leases(conn: Any, cfg: AcerOverflowConfig, *, now: Optional[int] = None) -> list[str]:
    """Release ledger entries whose card left ``running``, moved runs or passed its TTL."""
    if not cfg.enabled or not cfg.admission_lock:
        return []
    leases = read_leases(cfg)
    if not leases:
        return []
    now_ts = int(time.time()) if now is None else int(now)
    released: list[str] = []
    for task_id, entry in leases.items():
        try:
            row = conn.execute(
                "SELECT status, current_run_id FROM tasks WHERE id = ?", (task_id,),
            ).fetchone()
        except Exception:  # health: allow BLE001 -- a broken read must not wedge the tick
            return released
        stale = row is None or row[0] != "running"
        if not stale and isinstance(entry, dict):
            run_id = entry.get("run_id")
            if isinstance(run_id, int) and row[1] is not None and int(row[1]) != run_id:
                stale = True
            expires_at = entry.get("expires_at")
            if isinstance(expires_at, int) and expires_at <= now_ts:
                stale = True
        if stale and release_acer_lease(cfg, task_id=task_id):
            released.append(task_id)
    return released


# ---------------------------------------------------------------------------
# Dispatcher glue (the dispatcher keeps only the seam calls)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AcerRowDecision:
    """Per-row overflow gate for one dispatch candidate."""

    deferred: bool = False
    route: bool = False
    eligible: bool = False
    pinned: bool = False
    pi_first: bool = True
    profile_local_run: int = 0


def row_overflow_decision(
    conn: Any,
    overflow: Optional[AcerOverflowTick],
    task_id: str,
    *,
    board: Optional[str],
    assignee: str,
    per_profile_cap: Optional[int],
    per_profile_running: Mapping[str, int],
) -> AcerRowDecision:
    """Eligibility, pin rule and routing decision for one row, recording any pin deferral.

    With overflow None (dry_run / custom spawn_fn) or disabled the pin rule cannot act: the pin
    is active only while overflow is enabled, so a disabled rollback releases a card that already
    holds an ``acer_overflow_spawn`` event back to normal local dispatch.
    """
    if overflow is None:
        return AcerRowDecision(profile_local_run=per_profile_running.get(assignee, 0))
    plan = overflow.plan
    row = conn.execute(
        "SELECT id, assignee, workspace_kind, workspace_path, body FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    body = row["body"] if row is not None else ""
    eligible = bool(
        overflow.cfg.enabled and row is not None
        and acer_overflow_eligible(row, cfg=overflow.cfg, board=board)
    )
    # Pin only while overflow is enabled: the documented rollback switch
    # (`kanban.acer_overflow.enabled: false`) releases a previously routed card
    # back to normal local dispatch instead of deferring it forever.
    pinned = bool(
        overflow.cfg.enabled and row is not None
        and has_prior_overflow_spawn(conn, task_id)
        and not body_has_local_marker(body)
    )
    row_route = decide_row_route(
        cfg=overflow.cfg, plan=plan, routed_left=overflow.routed_left,
        routed_by_assignee=overflow.routed_by_assignee, base_left=overflow.base_left,
        per_profile_cap=per_profile_cap, profile_running=per_profile_running,
        assignee=assignee, eligible=eligible, pinned=pinned,
    )
    if row_route.pin_defer_reason:
        record_overflow_deferred(conn, task_id, reason=row_route.pin_defer_reason)
        return AcerRowDecision(
            deferred=True, eligible=eligible, pinned=pinned,
            pi_first=overflow.cfg.pi_first, profile_local_run=row_route.profile_local_run,
        )
    return AcerRowDecision(
        route=bool(row_route.route), eligible=eligible, pinned=pinned,
        pi_first=overflow.cfg.pi_first, profile_local_run=row_route.profile_local_run,
    )


@dataclass(frozen=True)
class OverflowRoutePlan:
    """Per-card Acer routing outcome: routed endpoint, failure text or a non-failing hold."""

    routed: bool = False
    halted: bool = False
    deferred: bool = False
    failure: Optional[str] = None
    remote_workspace: str = ""
    host: str = ""
    port: int = 0
    user: str = ""
    endpoint: str = ""
    lease_token: str = ""
    missing_workspace: bool = False


def prepare_overflow_route(
    conn: Any,
    overflow: Optional[AcerOverflowTick],
    task_id: str,
    *,
    board: Optional[str],
    dry_run: bool,
    pinned: bool,
    eligible: bool,
    route: bool,
) -> OverflowRoutePlan:
    """Per-card overflow preflight, admission lease and routed-only slot gate (design §2.3/§3.2).

    ``deferred`` records the non-failing ``acer_overflow_deferred`` hold (preflight unreachable,
    lease contention, or an eligible row held back by an Acer gate reason) and fails the row;
    ``halted`` fails the row with no event; ``failure`` is a refused/error preflight that must
    book ``spawn_failed`` and never fall back local (spec §12.7).
    """
    if overflow is None:
        return OverflowRoutePlan(routed=route)
    plan = overflow.plan
    failure: Optional[str] = None
    route_result = None
    route_endpoint = None
    lease_token = ""
    if route:
        preflight_ws = overflow_workspace_path(conn, task_id, board)
        route_result, route_endpoint = run_overflow_preflight(
            overflow.cfg, workspace=str(preflight_ws), board=board,
        )
        status = route_result.status if route_result is not None else "error"
        if status == "ok" and route_result is not None and route_result.remote_workspace:
            # Admission lease (design §3.2): the exclusive Acer job lock, taken after the preflight
            # proved the endpoint and before the claim, so contention never claims a card.
            if not dry_run and overflow.cfg.admission_lock and route_endpoint is not None:
                lease = acquire_acer_lease(overflow.cfg, task_id=task_id, endpoint=route_endpoint)
                if not lease.acquired:
                    record_overflow_deferred(conn, task_id, reason=lease.reason or "lease-failed")
                    return OverflowRoutePlan(deferred=True)
                lease_token = lease.token
        elif status == "unreachable":
            # Per-card preflight is authoritative: never write a spawn event. A pinned retry
            # never spawns local; a first attempt falls back to a base slot only when one is free.
            if pinned or (overflow.base_left is not None and overflow.base_left <= 0):
                record_overflow_deferred(conn, task_id, reason="unreachable")
                return OverflowRoutePlan(deferred=True)
            route = False
        else:
            # refused / error: never fall back local (spec §12.7).
            reason = route_result.reason if route_result is not None else "no preflight result"
            failure = f"acer overflow preflight: {reason}"
            route = False
    if (
        not route and failure is None and overflow.base_left is not None
        and overflow.base_left <= 0 and not dry_run
    ):
        # Overflow slots are routed-only: an ineligible (or locally-fallen-back) row cannot use one.
        # An eligible row held back by an Acer capacity / lock gate records the gate reason so the
        # card stream names why the spill did not happen (design D4 deferred reasons).
        if eligible and overflow.cfg.enabled and plan is not None and plan.reason in GATE_REASONS:
            record_overflow_deferred(conn, task_id, reason=plan.reason)
            return OverflowRoutePlan(halted=True, deferred=True)
        return OverflowRoutePlan(halted=True)
    if not route:
        return OverflowRoutePlan(failure=failure)
    missing = bool(route_endpoint is None or not route_result.remote_workspace)
    return OverflowRoutePlan(
        routed=True,
        remote_workspace="" if route_endpoint is None else str(route_result.remote_workspace),
        host="" if route_endpoint is None else str(route_endpoint.host),
        port=0 if route_endpoint is None else int(route_endpoint.port),
        user="" if route_endpoint is None else str(route_endpoint.user),
        endpoint="" if route_endpoint is None else str(route_endpoint.name),
        lease_token=lease_token,
        missing_workspace=missing,
    )


def apply_tick_budget(
    conn: Any,
    overflow: AcerOverflowTick,
    *,
    max_in_progress: Optional[int],
    base_capped: bool,
    running_count: int,
    total_running: Optional[int],
    pressure: str,
    sample_fn: Callable[[], Mapping[str, Any]],
    spawn_budget: Optional[int],
    max_spawn: Optional[int],
) -> tuple[bool, Optional[int]]:
    """Fold this tick's Stage 4 overflow plan into ``(may_spawn, spawn_budget)``.

    Disabled/guard-failed/unguarded plans are all zeros (no probe, no extra slot), so the base
    caps the caller computed stay exactly as shipped.  ``(False, None)`` with ``base_capped``
    means the base cap held the tick and the caller books ``capacity_blocked``.
    """
    overflow.plan = None
    overflow.base_left = None
    overflow.routed_left = 0
    overflow.routed_by_assignee = {}
    overflow.base_capped = bool(base_capped)
    if overflow.cfg.enabled:
        # Routed cards per assignee: subtracted from the Pi per-profile cap under pi_first.
        overflow.routed_by_assignee = count_routed_by_assignee(conn)
    if max_in_progress is not None:
        plan = plan_acer_overflow(
            conn, cfg=overflow.cfg, base_global=max_in_progress,
            explicit_base=overflow.explicit_base, running_total=total_running or 0,
            pressure=pressure, sample=sample_fn(),
        )
        overflow.plan = plan
        if plan.enabled:
            overflow.base_left = plan.base_remaining
        overflow_room = plan.overflow_room if plan.available else 0
        if overflow_room > 0:
            overflow.routed_left = overflow_room
            budget = overflow_room if spawn_budget is None else spawn_budget + overflow_room
            if max_spawn is not None:
                budget = min(budget, max_spawn - running_count)
            return True, budget
        if base_capped:
            return False, None
    return True, spawn_budget


def any_spawnable_review(
    conn: Any,
    review_rows: list[Any],
    *,
    profile_exists: Optional[Callable[[str], bool]],
    respawn_guard: Callable[..., Optional[str]],
    per_profile_cap: Optional[int] = None,
    per_profile_overrides: Optional[Mapping[str, int]] = None,
    per_profile_running: Optional[Mapping[str, int]] = None,
    overflow: Optional[AcerOverflowTick] = None,
    board: Optional[str] = None,
) -> bool:
    """Mirror review dispatch gates before reserving ready-lane capacity.

    Unimportable profiles fail open only when no allowlist is set.  A review row that the ready
    lane would refuse this tick — its assignee already at the per-profile cap, or respawn-guarded
    — cannot consume the reservation, so it must not withhold capacity from an otherwise ready
    task (one such row would pin ``ready_budget`` to 0).  With Acer overflow and no base slot
    left, only an eligible row that can actually take a routed slot may hold the reservation.
    """
    if not review_rows:
        return False
    from hermes_cli.kanban_dispatch_health import effective_per_profile_cap

    running = per_profile_running or {}
    plan = overflow.plan if overflow is not None else None
    active = bool(overflow is not None and plan is not None and plan.available)
    pi_first = overflow.cfg.pi_first if overflow is not None else True
    routed_by_assignee = overflow.routed_by_assignee if overflow is not None else {}
    only_routed = bool(
        overflow is not None and overflow.base_left is not None and overflow.base_left <= 0
    )
    for row in review_rows:
        assignee = row["assignee"]
        if not assignee:
            continue
        if profile_exists is not None and not profile_exists(assignee):
            continue
        eligible = False
        if overflow is not None and overflow.cfg.enabled:
            task_row = conn.execute(
                "SELECT id, assignee, workspace_kind, workspace_path, body FROM tasks WHERE id = ?",
                (row["id"],),
            ).fetchone()
            eligible = bool(
                task_row is not None and acer_overflow_eligible(task_row, cfg=overflow.cfg, board=board)
            )
        cap = effective_per_profile_cap(per_profile_cap, per_profile_overrides, assignee)
        route = None
        if overflow is not None:
            route = decide_row_route(
                cfg=overflow.cfg, plan=plan, routed_left=overflow.routed_left,
                routed_by_assignee=routed_by_assignee, base_left=overflow.base_left,
                per_profile_cap=cap, profile_running=running,
                assignee=assignee, eligible=eligible, pinned=False,
            )
            if route.route:
                if respawn_guard(conn, row["id"], lane="review") is None:
                    return True
                continue
            if only_routed:
                continue
        effective_cap = cap
        if (route is not None and not pi_first and effective_cap is not None and active
                and eligible and plan is not None):
            effective_cap = effective_cap + plan.per_profile_extra
        current = route.profile_local_run if route is not None else running.get(assignee, 0)
        if effective_cap is not None and current >= effective_cap:
            continue
        if respawn_guard(conn, row["id"], lane="review") is None:
            return True
    return False


def record_routed_spawn(
    conn: Any, claimed: Any, overflow: AcerOverflowTick, route: OverflowRoutePlan,
) -> None:
    """Write the run-scoped ``acer_overflow_spawn`` proof before the routed spawn."""
    record_overflow_spawn(
        conn, claimed.id, run_id=claimed.current_run_id,
        remote_workspace=route.remote_workspace, host=route.host, port=route.port,
        user=route.user, ssh_profile=overflow.cfg.ssh_profile, endpoint=route.endpoint,
    )


def account_routed_spawn(
    overflow: Optional[AcerOverflowTick], *, routed: bool, result: Any, claimed_id: str,
    assignee: Optional[str],
) -> None:
    """Consume one spawned slot on the tick state: the routed slot first, else the base slot."""
    if routed and overflow is not None:
        overflow.routed_left = max(0, overflow.routed_left - 1)
        if assignee:
            overflow.routed_by_assignee[assignee] = overflow.routed_by_assignee.get(assignee, 0) + 1
        result.acer_overflow_routed.append(claimed_id)
    elif overflow is not None and overflow.base_left is not None:
        overflow.base_left = max(0, overflow.base_left - 1)


# ---------------------------------------------------------------------------
# Tick telemetry: live overflow state for dispatcher-health + skipped-card log
# ---------------------------------------------------------------------------


def log_overflow_deferred(
    task_id: str,
    *,
    reason: str,
    assignee: str = "",
    eligible: bool = False,
    plan_reason: str = "",
) -> None:
    """Emit one structured ``acer_overflow_deferred`` log line with the eligibility reason."""
    _LOG.info(
        "acer_overflow_deferred %s",
        json.dumps(
            {
                "assignee": str(assignee or ""),
                "eligible": bool(eligible),
                "plan_reason": str(plan_reason or ""),
                "reason": str(reason or ""),
                "task_id": str(task_id),
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
    )


@dataclass(frozen=True)
class OverflowTickSummary:
    """Live Acer overflow state one dispatcher tick hands to the health warning."""

    enabled: bool = False
    available: bool = False
    reason: str = ""
    eligible_ready: int = 0
    ineligible_ready: int = 0
    routed_limit: int = 0
    routed_running: int = 0
    routed_headroom: int = 0
    overflow_room: int = 0
    routed_this_tick: int = 0
    deferred_reasons: tuple[tuple[str, int], ...] = ()


def summarize_overflow_tick(
    conn: Any,
    overflow: Optional[AcerOverflowTick],
    *,
    candidate_ids: Sequence[str] = (),
    routed_ids: Iterable[str] = (),
    spawned_ids: Iterable[str] = (),
    board: Optional[str] = None,
) -> Optional[OverflowTickSummary]:
    """Summarize one tick's live overflow state and log every skipped candidate.

    Returns ``None`` when no overflow tick exists (custom ``spawn_fn`` or dry run). The summary
    reports the planner's actual availability/reason and routed headroom plus eligibility counts
    over this tick's candidates, so the capacity warning never hardcodes a "no overflow target"
    claim. When overflow is enabled and the planner ran (``plan is not None``), every candidate
    that neither spawned nor routed gets a structured ``acer_overflow_deferred`` log line naming
    its eligibility reason (or the overflow reason that held it).
    """
    if overflow is None:
        return None
    plan = overflow.plan
    enabled = bool(overflow.cfg.enabled)
    if plan is not None:
        plan_reason = plan.reason
    elif enabled:
        plan_reason = "not-planned"
    else:
        plan_reason = "disabled"
    routed_set = {str(task_id) for task_id in routed_ids}
    spawned_set = {str(task_id) for task_id in spawned_ids}
    eligible_n = 0
    ineligible_n = 0
    deferred: dict[str, int] = {}
    for task_id in candidate_ids:
        row = conn.execute(
            "SELECT id, assignee, workspace_kind, workspace_path, body FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
        assignee = str(row["assignee"] or "") if row is not None else ""
        eligibility = (
            acer_overflow_eligibility(row, cfg=overflow.cfg, board=board)
            if row is not None
            else AcerEligibility(False, "task-row-missing")
        )
        if eligibility.eligible:
            eligible_n += 1
        else:
            ineligible_n += 1
        if not enabled or plan is None or task_id in routed_set or task_id in spawned_set:
            continue
        if not eligibility.eligible:
            reason = eligibility.reason or "ineligible"
        elif not plan.available:
            reason = plan_reason or "unavailable"
        elif plan.routed_headroom <= 0 or plan.overflow_room <= 0 or routed_set:
            reason = "routed-cap"
        else:
            reason = "deferred-this-tick"
        deferred[reason] = deferred.get(reason, 0) + 1
        log_overflow_deferred(
            task_id, reason=reason, assignee=assignee,
            eligible=eligibility.eligible, plan_reason=plan_reason,
        )
    return OverflowTickSummary(
        enabled=enabled,
        available=bool(plan is not None and plan.available),
        reason=plan_reason,
        eligible_ready=eligible_n,
        ineligible_ready=ineligible_n,
        routed_limit=int(plan.routed_limit) if plan is not None else 0,
        routed_running=int(plan.routed_running) if plan is not None else 0,
        routed_headroom=int(plan.routed_headroom) if plan is not None else 0,
        overflow_room=int(plan.overflow_room) if plan is not None else 0,
        routed_this_tick=len(routed_set),
        deferred_reasons=tuple(sorted(deferred.items(), key=lambda kv: (-kv[1], kv[0]))),
    )
