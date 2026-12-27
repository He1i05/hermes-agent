"""Stage 3 dynamic Acer overflow (``hermes-acer-bridge/spec.md`` §12).

Default OFF: with ``kanban.acer_overflow.enabled`` absent or false every dispatcher tick, cap,
spawn and worker policy is byte-identical to v1.0.8 — no probe, no extra slot, no
``acer_overflow_*`` event.  When the operator enables it, eligible ``builder``/``scout``
scratch cards (opt-in marker, no Pi-local deny token or foreign home path) may add one
routed overflow slot while the Acer is reachable, and the worker's terminal policy is
replaced wholesale by the validated ``acer-worker`` SSH scope.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

_LOG = logging.getLogger(__name__)

_ALLOWED_ROLES = frozenset({"builder", "scout"})
_DEFAULT_ROLES = ("builder", "scout")
_MARKER_ELIGIBLE = "ACER-ELIGIBLE: yes"
_MARKER_LOCAL = "ACER-LOCAL: yes"
_DENY_TOKENS = (
    "~/knowledge/wiki",
    "/home/juozas/knowledge/wiki",
    "~/.hermes/scripts",
    "/home/juozas/.hermes/scripts",
    "~/.hermes/config.yaml",
    "~/.hermes/profiles/",
    "~/.hermes/hermes-agent",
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
_HOME_PATH_RE = re.compile(r"(?:~/|/home/juozas/)[A-Za-z0-9_.\-/+@%~]*")
_DEFAULT_STATE_FILE = "~/.hermes/state/acer-overflow/availability.json"
_DEFAULT_SSH_PROFILE = "acer-worker"
_LOANER_STATE_FILE = "~/.hermes/state/acer-run/loaner-state.json"
_WARNED_MISCONFIG: set[str] = set()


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
    ssh_profile = raw.get("ssh_profile")
    ssh_profile = ssh_profile.strip() if isinstance(ssh_profile, str) and ssh_profile.strip() else _DEFAULT_SSH_PROFILE
    state_file = raw.get("state_file")
    state_file = state_file.strip() if isinstance(state_file, str) and state_file.strip() else _DEFAULT_STATE_FILE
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
        ssh_profile=ssh_profile,
        state_file=state_file,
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


def _body_has_eligible_marker(body: str) -> bool:
    return any(line.strip() == _MARKER_ELIGIBLE for line in body.splitlines())


def _home_path_is_allowed(raw: str, allowed_norm: set[str]) -> bool:
    text = raw.rstrip(".,;:)]}\"'")
    if not text:
        return True
    expanded = "/home/juozas/" + text[2:] if text.startswith("~/") else text
    norm = posixpath.normpath(expanded)
    for base in allowed_norm:
        if norm == base or norm.startswith(base.rstrip("/") + "/"):
            return True
    return False


def acer_overflow_eligible(task: Any, *, cfg: AcerOverflowConfig, board: Optional[str] = None) -> bool:
    """All §12.3 predicates must hold for the durable task row at claim time."""
    assignee = _task_field(task, "assignee")
    if not isinstance(assignee, str) or assignee not in cfg.roles or assignee not in _ALLOWED_ROLES:
        return False
    if _task_field(task, "workspace_kind") != "scratch":
        return False
    body = _task_field(task, "body")
    if not isinstance(body, str):
        return False
    if not _body_has_eligible_marker(body):
        return False
    if body_has_local_marker(body):
        return False
    for token in _DENY_TOKENS:
        if token in body:
            return False
    allowed: set[str] = set()
    task_id = _task_field(task, "id")
    if isinstance(task_id, str) and task_id:
        try:
            from hermes_cli import kanban_db as _kb

            allowed.add(posixpath.normpath(str(_kb.workspaces_root(board=board) / task_id)))
        except Exception:  # health: allow BLE001 S110 -- an unresolvable root just narrows the allow set
            pass
    ws_path = _task_field(task, "workspace_path")
    if isinstance(ws_path, str) and ws_path.strip():
        allowed.add(posixpath.normpath(ws_path.strip()))
    for match in _HOME_PATH_RE.finditer(body):
        if not _home_path_is_allowed(match.group(0), allowed):
            return False
    return True


# ---------------------------------------------------------------------------
# Availability cache + one bounded probe
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AcerAvailability:
    """Cached availability row persisted as 0600 JSON."""

    available: bool
    checked_at: int
    expires_at: int
    endpoint: str = ""
    reason: str = ""
    disarmed: bool = False
    failures: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "checked_at": self.checked_at,
            "expires_at": self.expires_at,
            "endpoint": self.endpoint,
            "reason": self.reason,
            "disarmed": self.disarmed,
            "failures": self.failures,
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


def _write_state(cfg: AcerOverflowConfig, state: AcerAvailability) -> None:
    """Atomic 0600 write inside a 0700 dir (tmp + ``os.replace``)."""
    path = _state_path(cfg)
    _ensure_dir_0700(path.parent)
    tmp = path.with_name(f".availability.{uuid.uuid4().hex}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            json.dump(state.as_dict(), handle, sort_keys=True)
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


def _state_from_dict(raw: Any) -> Optional[AcerAvailability]:
    if not isinstance(raw, dict):
        return None
    try:
        checked_at = int(raw.get("checked_at") or 0)
        expires_at = int(raw.get("expires_at") or 0)
        failures = int(raw.get("failures") or 0)
    except (TypeError, ValueError):
        return None
    return AcerAvailability(
        available=raw.get("available") is True,
        checked_at=checked_at,
        expires_at=expires_at,
        endpoint=str(raw.get("endpoint") or ""),
        reason=str(raw.get("reason") or "")[:200],
        disarmed=raw.get("disarmed") is True,
        failures=max(0, failures),
    )


def read_availability(cfg: AcerOverflowConfig, *, now: Optional[int] = None) -> Optional[AcerAvailability]:
    """Read the cached availability state; ``None`` when absent/unreadable."""
    return _state_from_dict(_read_json(_state_path(cfg)))


def _loaner_state_disarmed() -> bool:
    raw = _read_json(_expand_home(_LOANER_STATE_FILE))
    return isinstance(raw, dict) and raw.get("disarmed") is True


def _endpoint_from_host(host: str) -> str:
    return "tunnel" if host.strip() in {"127.0.0.1", "localhost", "::1"} else "lan"


def _probe_argv(settings: Any) -> list[str]:
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=2",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
    ]
    if settings.port and settings.port != 22:
        cmd += ["-p", str(settings.port)]
    if settings.key:
        cmd += ["-i", settings.key]
    cmd += ["--", f"{settings.user}@{settings.host}", "printf ACER_SSH_OK"]
    return cmd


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
    endpoint = _endpoint_from_host(settings.host)
    argv = _probe_argv(settings)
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
    if returncode == 0 and "ACER_SSH_OK" in stdout:
        state = AcerAvailability(
            available=True, checked_at=now, expires_at=now + cfg.probe_ttl_seconds,
            endpoint=endpoint, reason="", disarmed=False, failures=0,
        )
    elif returncode == 69 or "disarmed" in (stderr or "").lower():
        state = AcerAvailability(
            available=False, checked_at=now, expires_at=now + cfg.probe_backoff_max_seconds,
            endpoint=endpoint, reason="disarmed", disarmed=True, failures=0,
        )
    else:
        failures = (cached.failures if cached else 0) + 1
        if timed_out:
            reason = "probe-timeout"
        elif error:
            reason = error
        else:
            lines = [line.strip() for line in (stderr or stdout).splitlines() if line.strip()]
            reason = (lines[-1] if lines else f"probe-rc-{returncode}")[:200]
        state = AcerAvailability(
            available=False, checked_at=now, expires_at=now + _backoff_ttl(cfg, failures),
            endpoint=endpoint, reason=reason, disarmed=False, failures=failures,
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


def run_overflow_preflight(
    cfg: AcerOverflowConfig, *, workspace: str, board: Optional[str] = None,
):
    """Per-card preflight against the validated ``acer-worker`` profile (§12.7)."""
    validation = validate_acer_worker_scope(cfg.ssh_profile)
    if not validation.ok or validation.profile_home is None:
        from hermes_cli.kanban_ssh_preflight import SshPreflightResult

        return SshPreflightResult(status="error", reason=f"acer-worker scope invalid: {validation.reason}"), None
    from hermes_cli.kanban_ssh_preflight import run_ssh_preflight

    result = run_ssh_preflight(validation.profile_home, workspace=workspace, board=board)
    if result is None:
        from hermes_cli.kanban_ssh_preflight import SshPreflightResult

        return SshPreflightResult(
            status="error", reason="acer-worker profile is not an ssh profile with a remote root"
        ), None
    return result, validation.settings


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
    routed_limit = cfg.max_concurrent_acer_cards
    base_remaining = max(0, base_global - running_total)
    if not is_available:
        return AcerOverflowPlan(
            enabled=True, available=False, routed_limit=routed_limit,
            routed_running=routed_running, routed_headroom=0,
            base_remaining=base_remaining, total_room_over_base=0, overflow_room=0,
            reason=avail.reason or "unavailable",
        )
    global_extra = min(cfg.global_slots, cfg.max_concurrent_acer_cards)
    per_profile_extra = min(cfg.per_profile_slots, global_extra)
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
) -> None:
    """Write the run-scoped routing proof (and pinned-retry marker) before the spawn."""
    from hermes_cli import kanban_db as _kb

    payload = {
        "remote_workspace": str(remote_workspace),
        "host": str(host),
        "port": int(port),
        "user": str(user),
        "ssh_profile": str(ssh_profile),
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
# Dispatcher glue (the dispatcher keeps only the seam calls)
# ---------------------------------------------------------------------------


@dataclass
class OverflowTick:
    """Per-tick Stage 3 overflow state (``None`` for dry-run/custom spawn)."""

    cfg: AcerOverflowConfig
    explicit_base: bool = False
    plan: Optional[AcerOverflowPlan] = None
    base_left: Optional[int] = None
    routed_left: int = 0


def build_overflow_tick(kanban_cfg: Mapping[str, Any], *, max_in_progress: Optional[int]) -> OverflowTick:
    """Overflow state for one real dispatcher tick (``max_in_progress`` is the tick's cap)."""
    raw_mip = kanban_cfg.get("max_in_progress")
    explicit_base = bool(
        type(raw_mip) is int and raw_mip > 0
        and max_in_progress is not None and max_in_progress == raw_mip
    )
    return OverflowTick(cfg=load_acer_overflow_config(kanban_cfg), explicit_base=explicit_base)


def apply_tick_budget(
    conn: Any,
    overflow: OverflowTick,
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
    """Fold this tick's overflow plan into ``(may_spawn, spawn_budget)``.

    Disabled/guard-failed/unguarded plans are all zeros (no probe, no extra slot), so the base
    caps the caller computed stay exactly as shipped.
    """
    overflow.plan = None
    overflow.base_left = None
    overflow.routed_left = 0
    if max_in_progress is None:
        return True, spawn_budget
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


@dataclass(frozen=True)
class OverflowGate:
    """Per-row pin/eligibility decision taken before the per-profile cap."""

    eligible: bool = False
    pinned: bool = False
    routed: bool = False
    profile_extra: int = 0
    deferred_reason: Optional[str] = None

    def extended_cap(self, per_profile_cap: Optional[int]) -> Optional[int]:
        """Per-profile cap with this row's overflow headroom added (``None`` = uncapped)."""
        if per_profile_cap is None:
            return None
        return per_profile_cap + self.profile_extra


_NO_GATE = OverflowGate()


def _overflow_defer_reason(*, eligible: bool, active: bool) -> str:
    if not eligible:
        return "ineligible"
    if not active:
        return "unavailable"
    return "routed-cap"


def overflow_gate(
    conn: Any, overflow: Optional[OverflowTick], task_id: str, *, board: Optional[str],
) -> OverflowGate:
    """Eligibility, pin rule and routing decision for one row (``_NO_GATE`` without Stage 3)."""
    if overflow is None:
        return _NO_GATE
    plan = overflow.plan
    active = bool(plan is not None and plan.available)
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
    room = bool(active and overflow.routed_left > 0)
    if pinned and not (eligible and room):
        reason = _overflow_defer_reason(eligible=eligible, active=active)
        record_overflow_deferred(conn, task_id, reason=reason)
        return OverflowGate(eligible=eligible, pinned=True, deferred_reason=reason)
    return OverflowGate(
        eligible=eligible, pinned=pinned, routed=bool(eligible and room),
        profile_extra=plan.per_profile_extra if (active and eligible) else 0,
    )


@dataclass
class OverflowRoute:
    """Routed spawn decision for one row across the claim and post-claim gates."""

    routed: bool = False
    halted: bool = False
    deferred_ids: tuple[str, ...] = ()
    failure: Optional[str] = None
    remote_workspace: str = ""
    host: str = ""
    port: int = 0
    user: str = ""
    ssh_profile: str = ""
    tick: Optional[OverflowTick] = None

    def record_spawn(self, conn: Any, claimed: Any) -> None:
        """Write the run-scoped ``acer_overflow_spawn`` proof before the spawn (routed only)."""
        if not self.routed:
            return
        record_overflow_spawn(
            conn, claimed.id, run_id=claimed.current_run_id,
            remote_workspace=self.remote_workspace, host=self.host, port=self.port,
            user=self.user, ssh_profile=self.ssh_profile,
        )

    def spawned(self, task_id: str, result: Any) -> None:
        """Consume one slot after a successful spawn (routed slot first, else the base slot)."""
        if self.routed:
            if self.tick is not None:
                self.tick.routed_left = max(0, self.tick.routed_left - 1)
            result.acer_overflow_routed.append(task_id)
        elif self.tick is not None and self.tick.base_left is not None:
            self.tick.base_left = max(0, self.tick.base_left - 1)


def _overflow_workspace_path(conn: Any, task_id: str, board: Optional[str]) -> Path:
    """Pi-local shadow path a scratch card will use (same rule as ``resolve_workspace``)."""
    row = conn.execute(
        "SELECT workspace_path FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    if row is not None and isinstance(row["workspace_path"], str) and row["workspace_path"].strip():
        return Path(row["workspace_path"]).expanduser()
    from hermes_cli import kanban_db as _kb

    return _kb.workspaces_root(board=board) / task_id


def overflow_route_decision(
    conn: Any, overflow: Optional[OverflowTick], gate: OverflowGate, task_id: str, *,
    board: Optional[str], dry_run: bool,
) -> OverflowRoute:
    """Per-card preflight and the routed-only/base-left rule (spec §12.7)."""
    if overflow is None:
        return OverflowRoute()
    routed = gate.routed
    failure: Optional[str] = None
    route_result = route_settings = None
    if routed:
        preflight_ws = _overflow_workspace_path(conn, task_id, board)
        route_result, route_settings = run_overflow_preflight(
            overflow.cfg, workspace=str(preflight_ws), board=board,
        )
        status = route_result.status if route_result is not None else "error"
        if status == "ok" and route_result is not None and route_result.remote_workspace:
            if route_settings is None:  # pragma: no cover - validation.ok implies settings
                failure = "acer overflow preflight: missing remote workspace"
                routed = False
        elif status == "unreachable":
            # Per-card preflight is authoritative: never write a spawn event. A pinned retry
            # never spawns local; a first attempt falls back to a base slot only when one is free.
            if gate.pinned or (overflow.base_left is not None and overflow.base_left <= 0):
                record_overflow_deferred(conn, task_id, reason="unreachable")
                return OverflowRoute(halted=True, deferred_ids=(task_id,))
            routed = False
        else:
            # refused / error: never fall back local (spec §12.7).
            reason = route_result.reason if route_result is not None else "no preflight result"
            failure = f"acer overflow preflight: {reason}"
            routed = False
    if (
        not routed and failure is None
        and overflow.base_left is not None and overflow.base_left <= 0
        and not dry_run
    ):
        # Overflow slots are routed-only: an ineligible (or locally-fallen-back) row cannot use one.
        return OverflowRoute(halted=True)
    if not routed:
        return OverflowRoute(failure=failure)
    return OverflowRoute(
        routed=True,
        remote_workspace=str(route_result.remote_workspace),
        host=str(route_settings.host), port=int(route_settings.port),
        user=str(route_settings.user), ssh_profile=overflow.cfg.ssh_profile, tick=overflow,
    )


@dataclass(frozen=True)
class ReviewReservation:
    """Whether one review row may hold the shared ready-lane reservation this tick."""

    reserve: bool = True
    profile_cap: Optional[int] = None


def review_row_reservation(
    conn: Any, overflow: Optional[OverflowTick], task_id: str, per_profile_cap: Optional[int], *,
    board: Optional[str],
) -> ReviewReservation:
    """Effective per-profile cap for a review row, or ``reserve=False`` when it cannot take a slot."""
    if overflow is None:
        return ReviewReservation(profile_cap=per_profile_cap)
    plan = overflow.plan
    active = bool(plan is not None and plan.available)
    only_routed = overflow.base_left is not None and overflow.base_left <= 0
    eligible = False
    if overflow.cfg.enabled:
        row = conn.execute(
            "SELECT id, assignee, workspace_kind, workspace_path, body FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
        eligible = bool(
            row is not None and acer_overflow_eligible(row, cfg=overflow.cfg, board=board)
        )
    if only_routed and not (active and eligible and overflow.routed_left > 0):
        return ReviewReservation(reserve=False)
    cap = per_profile_cap
    if per_profile_cap is not None and active and eligible and plan is not None:
        cap = per_profile_cap + plan.per_profile_extra
    return ReviewReservation(profile_cap=cap)
