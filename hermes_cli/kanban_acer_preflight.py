"""Acer availability preflight and keep-awake lease for Acer-bound kanban workers.

An SSH worker profile whose terminal targets the Acer compute bridge (tunnel
``127.0.0.1:22222`` or LAN ``192.168.8.231``) runs this preflight before the SSH spawn
check: ``acer-run status --json`` is parsed for the shared keep-awake lock (``lease_active``,
``lease_pids``, ``lock_free``) and the host state.  The Aspire S5-371 is Wi-Fi only and has
no S5 Wake-on-LAN/RTC wake: an off host is reported for a manual power button, never waited
on.  ``acer-run status`` does not report a lease age, so ``lease_age_seconds`` stays ``None``
and the observed holder is the lease pid list.

Only an *available* Acer runs the card: the preflight acquires a bounded keep-awake lease
(``acer-run lease --minutes N --json``, shared flock on ``/run/lock/acer-hermes.lock``) so
the 180-minute idle-poweroff cannot kill it mid-run.  A leased, unavailable or off Acer
spawns on the Pi instead when the profile sets ``ssh_unreachable_fallback: local`` (the
existing run-scoped local-fallback worker-env seam); without that setting the spawn is
refused.  A disarmed (loaned) Acer is a refusal, never a fallback: the live ``acer-run``
CLI reports it as ``acer-run: lease failed: disarmed=yes`` on stderr with rc 1 and empty
stdout (a JSON ``disarmed: true`` flag or rc 2 stdout form is also recognised).  A lease
acquired here is released only when every current holder is ours; another holder's lease
is left to expire.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

_LOG = logging.getLogger(__name__)

ACER_LAN_HOST_DEFAULT = "192.168.8.231"
ACER_TUNNEL_HOST_DEFAULT = "127.0.0.1"
ACER_TUNNEL_PORT_DEFAULT = 22222
DEFAULT_LEASE_MINUTES = 180
MAX_LEASE_MINUTES = 720
STATUS_TIMEOUT_SECONDS = 30.0
LEASE_TIMEOUT_SECONDS = 30.0

STATE_AVAILABLE = "available"
STATE_LEASED = "leased"
STATE_OFF = "off"
STATE_UNAVAILABLE = "unavailable"

ACER_GATE_NOT_ACER = "not_acer"
ACER_GATE_PROCEED = "proceed"
ACER_GATE_FALLBACK_LOCAL = "fallback_local"
ACER_GATE_ABORT = "abort"

_NO_S5_WAKE_NOTE = (
    "the Aspire S5-371 is Wi-Fi only with no S5 Wake-on-LAN/RTC wake: press the power "
    "button once or use the Pi fallback"
)
_UNREACHABLE_RE = re.compile(r"acer:\s*unreachable\s*\(([^)]*)\)")
_STATUS_FAILED_RE = re.compile(r"acer-run:\s*status failed:\s*(.*)")
_FIELD_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_YES = frozenset({"yes", "true", "1"})
_NO = frozenset({"no", "false", "0"})


@dataclass(frozen=True)
class AcerStatusSnapshot:
    """One classified read of ``acer-run status --json`` (or its text/error form)."""

    state: str
    reachable: bool = True
    endpoint: str = ""
    lease_active: Optional[bool] = None
    lease_pids: tuple[str, ...] = ()
    lease_holder: str = ""
    lease_age_seconds: Optional[int] = None
    lock_free: Optional[bool] = None
    idle_timer: str = ""
    battery_status: str = ""
    mem_avail_mb: Optional[int] = None
    active_units: tuple[str, ...] = ()
    reason: str = ""

    def payload(self) -> dict[str, Any]:
        """Machine-readable observation recorded on the task event."""
        return {
            "state": self.state,
            "reachable": self.reachable,
            "endpoint": self.endpoint,
            "lease_active": self.lease_active,
            "lease_pids": ",".join(self.lease_pids),
            "lease_holder": self.lease_holder,
            "lease_age_seconds": self.lease_age_seconds,
            "lock_free": self.lock_free,
            "idle_timer": self.idle_timer,
            "battery_status": self.battery_status,
            "mem_avail_mb": self.mem_avail_mb,
            "active_units": ",".join(self.active_units),
            "no_s5_wake": True,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class AcerLease:
    """Result of one ``acer-run lease`` acquisition attempt."""

    acquired: bool = False
    pid: str = ""
    minutes: int = 0
    seconds: int = 0
    endpoint: str = ""
    binary: str = ""
    refused: bool = False
    reason: str = ""

    def payload(self) -> dict[str, Any]:
        return {
            "acquired": self.acquired,
            "lease_pid": self.pid,
            "lease_minutes": self.minutes,
            "lease_seconds": self.seconds,
            "endpoint": self.endpoint,
            "refused": self.refused,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class AcerGateDecision:
    """Outcome of the Acer availability preflight for one claimed spawn."""

    action: str
    snapshot: Optional[AcerStatusSnapshot] = None
    lease: Optional[AcerLease] = None
    reason: str = ""


# ---------------------------------------------------------------------------
# Parsing (pure)
# ---------------------------------------------------------------------------


def _flag(raw: Any) -> Optional[bool]:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text:
        return None
    if text in _YES:
        return True
    if text in _NO:
        return False
    return None


def _list_field(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple, set)):
        items = [str(item).strip() for item in raw]
    else:
        items = [part.strip() for part in re.split(r"[,\s]+", str(raw))]
    return tuple(dict.fromkeys(item for item in items if item and item != "none"))


def _int_field(raw: Any) -> Optional[int]:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return None


def _endpoint_name(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    return text.split(None, 1)[0]


def _status_fields_from_text(stdout: str) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if ":" in line:
            key, value = line.split(":", 1)
            key = key.strip()
            if _FIELD_KEY_RE.match(key):
                data[key] = value.strip()
        elif "=" in line:
            key, value = line.split("=", 1)
            if _FIELD_KEY_RE.match(key.strip()):
                data[key.strip()] = value.strip()
    return data


def _snapshot_from_fields(data: dict[str, Any]) -> AcerStatusSnapshot:
    endpoint = _endpoint_name(data.get("endpoint", ""))
    lease_pids = _list_field(data.get("lease_pids"))
    has_lease_fields = any(k in data for k in ("lease_active", "lease_pids", "lock_free"))
    lease_active = _flag(data.get("lease_active"))
    if lease_active is None and "lease_active" not in data and lease_pids:
        lease_active = True
    lock_free = _flag(data.get("lock_free"))
    if lease_pids:
        holder = ",".join(lease_pids)
    elif lease_active:
        holder = "unknown"
    else:
        holder = "none"
    if lease_active is True:
        state = STATE_LEASED
        reason = f"Acer leased by holder pid(s) {holder} (lease_age=unknown)"
    elif lock_free is False:
        state = STATE_LEASED
        reason = "Acer keep-awake lock held by another job (lock_free=no)"
    else:
        state = STATE_AVAILABLE
        reason = "" if has_lease_fields else "lease fields absent from acer-run status"
    return AcerStatusSnapshot(
        state=state,
        reachable=True,
        endpoint=endpoint,
        lease_active=lease_active,
        lease_pids=lease_pids,
        lease_holder=holder,
        lock_free=lock_free,
        idle_timer=str(data.get("idle_timer", "") or "").strip(),
        battery_status=str(data.get("battery_status", "") or "").strip(),
        mem_avail_mb=_int_field(data.get("mem_avail_mb")),
        active_units=_list_field(data.get("active_units")),
        reason=reason,
    )


def parse_acer_status(returncode: int, stdout: str = "", stderr: str = "") -> AcerStatusSnapshot:
    """Classify one ``acer-run status`` invocation (JSON, text, or failure output).

    States: ``available`` (reachable, lease lock free), ``leased`` (someone holds the
    keep-awake lock or a lease), ``off`` (both LAN and tunnel probes failed — the S5-371
    powered-off signature, not wakeable remotely) and ``unavailable`` (the status could
    not be read, or a single-endpoint probe failed).
    """
    out = stdout or ""
    err = stderr or ""
    combined = "\n".join(part for part in (out.strip(), err.strip()) if part)
    unreachable = _UNREACHABLE_RE.search(combined)
    if unreachable:
        detail = unreachable.group(1).strip()
        if "lan:unreachable" in detail and "tunnel:unreachable" in detail:
            return AcerStatusSnapshot(
                state=STATE_OFF,
                reachable=False,
                reason=f"Acer off or unreachable ({detail}); {_NO_S5_WAKE_NOTE}",
            )
        return AcerStatusSnapshot(
            state=STATE_UNAVAILABLE,
            reachable=False,
            reason=f"Acer unreachable ({detail}); {_NO_S5_WAKE_NOTE}",
        )
    if returncode != 0:
        failed = _STATUS_FAILED_RE.search(combined)
        if failed:
            detail = failed.group(1).strip()
        elif combined:
            detail = combined.splitlines()[-1].strip()
        else:
            detail = ""
        detail = detail or f"exit code {returncode}"
        return AcerStatusSnapshot(
            state=STATE_UNAVAILABLE,
            reachable=False,
            reason=f"acer-run status failed: {detail[:300]}",
        )
    data: dict[str, Any] = {}
    stripped = out.strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            data = parsed
    if not data:
        data = _status_fields_from_text(out)
    if not data:
        return AcerStatusSnapshot(
            state=STATE_UNAVAILABLE,
            reachable=False,
            reason="acer-run status returned no parseable fields",
        )
    return _snapshot_from_fields(data)


# ---------------------------------------------------------------------------
# Host resolution
# ---------------------------------------------------------------------------


def _acer_endpoints() -> tuple[tuple[str, Optional[int]], ...]:
    lan_host = os.environ.get("ACER_LAN_HOST", ACER_LAN_HOST_DEFAULT).strip() or ACER_LAN_HOST_DEFAULT
    tunnel_host = (
        os.environ.get("ACER_TUNNEL_HOST", ACER_TUNNEL_HOST_DEFAULT).strip()
        or ACER_TUNNEL_HOST_DEFAULT
    )
    try:
        tunnel_port = int(os.environ.get("ACER_TUNNEL_PORT", str(ACER_TUNNEL_PORT_DEFAULT)))
    except ValueError:
        tunnel_port = ACER_TUNNEL_PORT_DEFAULT
    return ((lan_host, None), (tunnel_host, tunnel_port))


def is_acer_profile(settings: Any) -> bool:
    """True when an SSH profile's endpoint is the Acer bridge (tunnel or LAN)."""
    host = (getattr(settings, "host", "") or "").strip().lower()
    port = getattr(settings, "port", None)
    if not host:
        return False
    for expected_host, expected_port in _acer_endpoints():
        if host != expected_host.lower():
            continue
        if expected_port is None or port == expected_port:
            return True
    return False


def find_acer_run() -> Optional[str]:
    """Locate the ``acer-run`` CLI (gateway unit PATH includes ``~/.local/bin``)."""
    found = shutil.which("acer-run")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "acer-run"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


# ---------------------------------------------------------------------------
# Subprocess seam
# ---------------------------------------------------------------------------


def _run_acer(binary: str, args: list[str], *, timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        [binary, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        check=False,
    )


def run_acer_status(binary: str, *, timeout: float = STATUS_TIMEOUT_SECONDS) -> AcerStatusSnapshot:
    try:
        proc = _run_acer(binary, ["status", "--json"], timeout=timeout)
    except subprocess.TimeoutExpired:
        return AcerStatusSnapshot(
            state=STATE_UNAVAILABLE,
            reachable=False,
            reason=f"acer-run status timed out after {timeout:g}s",
        )
    except OSError as exc:
        return AcerStatusSnapshot(
            state=STATE_UNAVAILABLE, reachable=False, reason=f"could not run acer-run: {exc}"
        )
    return parse_acer_status(proc.returncode, proc.stdout or "", proc.stderr or "")


def _clamp_lease_minutes(minutes: Any) -> int:
    try:
        value = int(minutes)
    except (TypeError, ValueError):
        return DEFAULT_LEASE_MINUTES
    return max(1, min(MAX_LEASE_MINUTES, value))


def acquire_lease(
    binary: str,
    minutes: int = DEFAULT_LEASE_MINUTES,
    *,
    timeout: float = LEASE_TIMEOUT_SECONDS,
) -> AcerLease:
    """Acquire a keep-awake lease (shared flock on ``/run/lock/acer-hermes.lock``)."""
    lease_minutes = _clamp_lease_minutes(minutes)
    try:
        proc = _run_acer(
            binary, ["lease", "--minutes", str(lease_minutes), "--json"], timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return AcerLease(
            minutes=lease_minutes,
            binary=binary,
            reason=f"acer-run lease timed out after {timeout:g}s",
        )
    except OSError as exc:
        return AcerLease(
            minutes=lease_minutes, binary=binary, reason=f"could not run acer-run lease: {exc}"
        )
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    data: dict[str, Any] = {}
    if out.startswith("{"):
        try:
            parsed = json.loads(out)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            data = parsed
    if not data:
        data = _status_fields_from_text(out)
    pid = str(data.get("lease_pid", "") or "").strip()
    if not pid:
        # The human-readable form prints ``lease: pid=<n> minutes=<n> endpoint=<name>``.
        pid_match = re.search(r"\bpid=([0-9]+)", out)
        if pid_match:
            pid = pid_match.group(1)
    disarmed = _flag(data.get("disarmed")) is True
    failed = _flag(data.get("lease_failed")) is True
    if proc.returncode != 0 or disarmed or failed or not pid:
        # The live CLI shape on a disarmed host: the remote echoes ``disarmed=yes`` and
        # exits 2, and the outer ``acer-run`` prints ``acer-run: lease failed:
        # disarmed=yes`` to stderr with rc 1 and empty stdout.  Keep the JSON
        # ``disarmed: true`` flag and rc 2 stdout shapes.  Ordinary lease failures
        # (lock timeout, transport/SSH error) never mention ``disarmed``.
        disarmed_lease = (
            disarmed
            or (proc.returncode == 2 and "disarmed" in out)
            or (proc.returncode != 0 and "disarmed" in err.lower())
        )
        if disarmed_lease:
            reason = "Acer is disarmed (loaner mode); refusing Acer work"
            refused = True
        else:
            detail = ""
            for chunk in (out, err):
                if chunk:
                    detail = chunk.splitlines()[-1].strip()
                    break
            reason = f"acer-run lease failed: {detail or f'exit code {proc.returncode}'}"[:300]
            refused = False
        return AcerLease(
            acquired=False,
            minutes=lease_minutes,
            endpoint=_endpoint_name(data.get("endpoint")),
            binary=binary,
            refused=refused,
            reason=reason,
        )
    seconds = _int_field(data.get("lease_seconds")) or lease_minutes * 60
    return AcerLease(
        acquired=True,
        pid=pid,
        minutes=lease_minutes,
        seconds=seconds,
        endpoint=_endpoint_name(data.get("endpoint")),
        binary=binary,
    )


def release_owned_lease(
    lease: Optional[AcerLease], *, timeout: float = LEASE_TIMEOUT_SECONDS
) -> str:
    """Release a lease acquired here only when every current lease holder is ours.

    ``acer-run lease --release`` stops every ``flock -s /run/lock/acer-hermes.lock sleep``
    holder on the host, so it runs only when the observed ``lease_pids`` are all ours.
    Another holder's lease is left for its TTL to expire — the shared flock is respected.
    """
    if lease is None or not lease.acquired or not lease.pid or not lease.binary:
        return "no lease acquired"
    snapshot = run_acer_status(lease.binary, timeout=timeout)
    if not snapshot.reachable:
        return f"skipped: Acer unreachable ({snapshot.reason})"
    current = set(snapshot.lease_pids)
    owned = {lease.pid}
    if not current:
        return "already released (no active lease pids)"
    if not current.issubset(owned):
        others = ",".join(sorted(current - owned))
        return f"skipped: other lease holder(s) {others} present; left lease to TTL expiry"
    try:
        proc = _run_acer(lease.binary, ["lease", "--release"], timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return f"failed: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:200]
        return f"failed: {detail or f'exit code {proc.returncode}'}"
    _LOG.info("kanban acer preflight: released own keep-awake lease pid=%s", lease.pid)
    return "released"


# ---------------------------------------------------------------------------
# Dispatch gate
# ---------------------------------------------------------------------------


def _record_acer_event(conn, task, kind: str, payload: dict[str, Any]) -> None:
    from hermes_cli import kanban_db as _kb

    with _kb.write_txn(conn):
        _kb._append_event(conn, task.id, kind, payload, run_id=task.current_run_id)


def _handle_acer_unavailable(
    conn,
    task,
    result,
    snapshot: AcerStatusSnapshot,
    lease: Optional[AcerLease],
    fallback: str,
    failure_limit: int,
) -> AcerGateDecision:
    from hermes_cli.kanban_db_dispatch import _record_task_failure

    reason = snapshot.reason or f"Acer {snapshot.state}"
    refused = lease is not None and lease.refused
    if fallback == "local" and not refused:
        _record_acer_event(
            conn,
            task,
            "acer_fallback_local",
            {
                **snapshot.payload(),
                "action": "pi",
                "backend": "local",
                "fallback_reason": reason,
                "lease": lease.payload() if lease is not None else None,
            },
        )
        return AcerGateDecision(
            ACER_GATE_FALLBACK_LOCAL, snapshot=snapshot, lease=lease, reason=reason
        )
    auto_blocked = _record_task_failure(
        conn,
        task.id,
        f"acer preflight: {reason}",
        outcome="spawn_failed",
        failure_limit=failure_limit,
        release_claim=True,
        end_run=True,
    )
    if auto_blocked:
        result.auto_blocked.append(task.id)
    return AcerGateDecision(ACER_GATE_ABORT, snapshot=snapshot, lease=lease, reason=reason)


def acer_preflight_gate(
    conn,
    task,
    workspace,
    result,
    *,
    board: Optional[str] = None,
    failure_limit: int,
    spawn_fn=None,
    lease_minutes: int = DEFAULT_LEASE_MINUTES,
) -> AcerGateDecision:
    """Pre-spawn Acer availability check + lease acquisition for one claimed task.

    Returns ``ACER_GATE_NOT_ACER`` for non-Acer/ssh-absent profiles (and custom ``spawn_fn``
    integrations), ``ACER_GATE_PROCEED`` when the Acer is available (with a lease when one could
    be acquired) or when ``acer-run`` is absent (the SSH preflight still decides),
    ``ACER_GATE_FALLBACK_LOCAL`` when the run-scoped local fallback was recorded (spawn on the
    Pi, skip the SSH preflight), and ``ACER_GATE_ABORT`` when a ``spawn_failed`` was booked.
    """
    if spawn_fn is not None:
        return AcerGateDecision(ACER_GATE_NOT_ACER)
    from hermes_cli import profiles
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.kanban_ssh_preflight import ssh_profile_settings
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable

    try:
        profile_home = profiles.resolve_profile_env(task.assignee or "")
    except (FileNotFoundError, ValueError):
        return AcerGateDecision(ACER_GATE_NOT_ACER)
    try:
        settings = ssh_profile_settings(profile_home)
    except (ConfigBackendUnavailable, TerminalPolicyUnavailable):
        return AcerGateDecision(ACER_GATE_NOT_ACER)
    except Exception as exc:  # health: allow BLE001 -- an unreadable policy defers to the ssh preflight
        _LOG.debug("kanban acer preflight: profile policy unavailable: %s", exc)
        return AcerGateDecision(ACER_GATE_NOT_ACER)
    if settings is None or not is_acer_profile(settings):
        return AcerGateDecision(ACER_GATE_NOT_ACER)
    binary = find_acer_run()
    if not binary:
        _LOG.info("kanban acer preflight: acer-run not found; deferring to ssh preflight")
        return AcerGateDecision(ACER_GATE_PROCEED, reason="acer-run not found on PATH")
    snapshot = run_acer_status(binary)
    lease: Optional[AcerLease] = None
    if snapshot.state == STATE_AVAILABLE:
        lease = acquire_lease(binary, lease_minutes)
        if lease.acquired:
            _record_acer_event(
                conn,
                task,
                "acer_preflight",
                {**snapshot.payload(), "action": "acer", "lease": lease.payload()},
            )
            return AcerGateDecision(
                ACER_GATE_PROCEED, snapshot=snapshot, lease=lease, reason="available"
            )
        snapshot = replace(snapshot, state=STATE_UNAVAILABLE, reason=lease.reason)
    return _handle_acer_unavailable(
        conn, task, result, snapshot, lease, settings.unreachable_fallback, failure_limit
    )


def run_spawn_preflight(
    conn,
    task,
    workspace,
    result,
    *,
    board: Optional[str],
    failure_limit: int,
    spawn_fn,
    overflow_routed: bool = False,
    acer_gate=None,
    ssh_gate=None,
) -> Optional[AcerGateDecision]:
    """Acer availability preflight, then the SSH spawn preflight for one claimed task.

    ``None`` means the spawn was refused and a failure was already booked; otherwise the
    returned gate carries any keep-awake lease acquired for the spawn.  The gates are injected
    so the dispatcher's ``kanban_db_dispatch`` module remains the monkeypatch seam.
    """
    from hermes_cli.kanban_ssh_preflight import SSH_FALLBACK_LOCAL, ssh_preflight_gate

    gate = acer_gate or acer_preflight_gate
    ssh = ssh_gate or ssh_preflight_gate
    acer = gate(
        conn, task, workspace, result, board=board, failure_limit=failure_limit, spawn_fn=spawn_fn,
    )
    if acer.action == ACER_GATE_ABORT:
        return None
    if acer.action == ACER_GATE_FALLBACK_LOCAL:
        return acer
    ssh_decision = ssh(
        conn, task, workspace, result, board=board, failure_limit=failure_limit, spawn_fn=spawn_fn,
        overflow_routed=overflow_routed,
    )
    if ssh_decision is None:
        release_owned_lease(acer.lease)
        return None
    if ssh_decision == SSH_FALLBACK_LOCAL:
        release_owned_lease(acer.lease)
    return acer
