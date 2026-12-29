"""Pre-spawn SSH health check for an ssh-backend kanban worker profile.

Stage 2 contract (``hermes-acer-bridge/spec.md`` §11.3): one bounded ``ssh`` call that prints
``ACER_SSH_OK`` and creates the mapped remote workspace.  Only connection-class failures are
``unreachable`` (eligible for the local fallback); auth/account/mkdir failures are ``refused``
and never fall back, so a reachable-but-disarmed or locked endpoint is not re-routed to the Pi.
Profiles whose terminal backend is not ``ssh`` or that set no ``ssh_remote_workspace_root`` are
untouched (``None`` result, no ssh call).
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Return value of ``ssh_preflight_gate`` when the run-scoped local fallback was recorded.
SSH_FALLBACK_LOCAL = "fallback_local"
_UNREACHABLE_STDERR_RE = re.compile(
    r"Connection refused|Connection timed out|Connection reset|Operation timed out|"
    r"No route to host|Network is unreachable|Could not resolve hostname|Connection closed",
    re.IGNORECASE,
)
_TRUTHY = frozenset({"true", "1", "yes"})


@dataclass(frozen=True)
class SshProfileSettings:
    """Effective SSH terminal settings resolved from one profile home."""

    host: str
    user: str
    port: int
    key: str
    remote_workspace_root: str
    unreachable_fallback: str
    sync_files: bool
    passthrough_env: bool


@dataclass(frozen=True)
class SshPreflightResult:
    """Outcome of one preflight: ``ok`` / ``unreachable`` / ``refused`` / ``error``."""

    status: str
    remote_workspace: Optional[str] = None
    reason: str = ""
    fallback: str = ""


def ssh_profile_settings(profile_home: str | os.PathLike[str]) -> Optional[SshProfileSettings]:
    """Resolve a profile's effective ``TERMINAL_*`` policy; ``None`` unless the backend is ssh."""
    from terminal_backends.terminal_scope import build_profile_terminal_scope

    scope = build_profile_terminal_scope(Path(profile_home))

    def _flag(name: str, default: bool) -> bool:
        raw = scope.get(name)
        return default if raw is None else str(raw).strip().lower() in _TRUTHY

    if (scope.get("TERMINAL_ENV") or "local").strip().lower() != "ssh":
        return None
    port_raw = (scope.get("TERMINAL_SSH_PORT") or "22").strip()
    try:
        port = int(port_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid TERMINAL_SSH_PORT {port_raw!r}") from exc
    return SshProfileSettings(
        host=(scope.get("TERMINAL_SSH_HOST") or "").strip(),
        user=(scope.get("TERMINAL_SSH_USER") or "").strip(),
        port=port,
        key=(scope.get("TERMINAL_SSH_KEY") or "").strip(),
        remote_workspace_root=(scope.get("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT") or "").strip(),
        unreachable_fallback=(scope.get("TERMINAL_SSH_UNREACHABLE_FALLBACK") or "").strip().lower(),
        sync_files=_flag("TERMINAL_SSH_SYNC_FILES", True),
        passthrough_env=_flag("TERMINAL_SSH_PASSTHROUGH_ENV", True),
    )


def ssh_base_argv(
    *, host: str, user: str, port: int, key: str, connect_timeout: Optional[float] = None,
) -> list[str]:
    """Shared ``ssh`` option/target prefix (no remote command)."""
    timeout = 10 if connect_timeout is None else connect_timeout
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", f"ConnectTimeout={timeout:g}",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
    ]
    if port and port != 22:
        cmd += ["-p", str(port)]
    if key:
        cmd += ["-i", key]
    cmd += ["--", f"{user}@{host}"]
    return cmd


def preflight_argv(
    settings: SshProfileSettings, remote_workspace: str, *, connect_timeout: Optional[float] = None,
) -> list[str]:
    """The single preflight ssh invocation: prints the marker and creates the remote workspace."""
    return ssh_base_argv(
        host=settings.host, user=settings.user, port=settings.port, key=settings.key,
        connect_timeout=connect_timeout,
    ) + [f"printf ACER_SSH_OK && mkdir -p -- {shlex.quote(remote_workspace)}"]


def classify_ssh_failure(
    returncode: int, stdout: str = "", stderr: str = "", *, timed_out: bool = False,
) -> tuple[str, str]:
    """Classify a failed preflight as ``("unreachable"|"refused", reason)``.

    Only connection-class failures (or a timeout) are ``unreachable``; everything else —
    permission denied, locked account, host-key refusal, mkdir errors — is ``refused``.
    """
    text = (stderr or stdout or "").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    summary = (lines[-1] if lines else "")[:300]
    if timed_out:
        return "unreachable", summary or "ssh preflight timed out"
    # Stage 3: the acer-hermes-ssh-shell shim exits 69 when /etc/acer-hermes.disabled exists;
    # a disarmed endpoint is a refusal, never an unreachable fallback (spec §12.7).
    if returncode == 69 or "disarmed" in (stderr or stdout or "").lower():
        return "refused", "disarmed"
    if returncode == 255 and _UNREACHABLE_STDERR_RE.search(text):
        return "unreachable", summary or "ssh endpoint unreachable"
    return "refused", summary or f"ssh exited with code {returncode}"


def spawn_callable(spawn_fn):
    """Callable ``_dispatch_lane_task`` invokes for the spawn (custom integration or default)."""
    if spawn_fn is not None:
        return spawn_fn
    from hermes_cli.kanban_db_dispatch import _default_spawn

    return _default_spawn


def ssh_preflight_gate(
    conn, task, workspace, result, *, board=None, failure_limit, spawn_fn=None,
    overflow_routed: bool = False,
):
    """Dispatcher spawn-time check for an SSH-backend worker profile.

    Returns ``None`` when the spawn must abort (``spawn_failed`` already booked),
    ``SSH_FALLBACK_LOCAL`` when the run-scoped local fallback was recorded (the worker runs
    on the Pi), or ``True`` when the spawn may proceed on the SSH host. Custom ``spawn_fn``
    integrations are untouched. Non-ssh profiles and ssh profiles without a remote
    workspace root return ``True`` without any ssh call.

    ``overflow_routed`` skips the gate: an Acer-routed row already passed the authoritative
    per-card overflow preflight against its cached endpoint, so a tunnel-only outage here must not
    write ``ssh_fallback_local`` and offload the card back to the Pi (design §2.3).

    The fallback decision is recorded as a run-scoped ``ssh_fallback_local`` event, never in
    the worker client's environment: the client strips ``HERMES_KANBAN_*`` before its owner
    RPC, so the worker turn reads the event through ``build_kanban_policy`` into
    ``context['fallback_backend']`` and ``bind_worker_context`` exports
    ``HERMES_KANBAN_FALLBACK_BACKEND=local`` in the worker's own environment.
    """
    if spawn_fn is not None or overflow_routed:
        return True
    from hermes_cli import kanban_db as _kb
    from hermes_cli.kanban_db_dispatch import _record_task_failure
    from hermes_cli.profiles import resolve_profile_env

    try:
        profile_home = resolve_profile_env(task.assignee or "")
    except (FileNotFoundError, ValueError):
        return True
    preflight = run_ssh_preflight(profile_home, workspace=str(workspace), board=board)
    if preflight is None or preflight.status == "ok":
        return True
    if preflight.status == "unreachable" and preflight.fallback == "local":
        with _kb.write_txn(conn):
            _kb._append_event(conn, task.id, "ssh_fallback_local", {
                "remote_workspace": preflight.remote_workspace,
                "reason": preflight.reason,
                "backend": "local",
            }, run_id=task.current_run_id)
        return SSH_FALLBACK_LOCAL
    auto_blocked = _record_task_failure(
        conn, task.id, f"ssh preflight: {preflight.reason}",
        outcome="spawn_failed", failure_limit=failure_limit, release_claim=True, end_run=True,
    )
    if auto_blocked:
        result.auto_blocked.append(task.id)
    return None


def run_ssh_preflight(
    profile_home: str | os.PathLike[str], *, workspace: str, board: Optional[str] = None,
    timeout: float = 15, settings_override: Optional[SshProfileSettings] = None,
    connect_timeout: Optional[float] = None,
) -> Optional[SshPreflightResult]:
    """Run the one-shot preflight for *workspace*.

    ``None`` when the profile is not ssh or sets no remote workspace root (nothing to check), or
    when the profile's own config cannot be resolved at all (config-plane outage, unreadable
    policy: the spawn path owns those errors). Otherwise an :class:`SshPreflightResult` with
    status ``ok``, ``unreachable``, ``refused`` or ``error`` (configuration problems, missing
    ssh binary, unmappable workspace).

    ``settings_override`` pins the host/port to the endpoint the overflow probe cached (design
    §2.3); the profile stays the single source of every other credential.
    """
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable

    if settings_override is not None:
        settings: Optional[SshProfileSettings] = settings_override
    else:
        try:
            settings = ssh_profile_settings(profile_home)
        except ConfigBackendUnavailable:
            # Config-plane outage: the spawn path binds the profile scope and defers the card as an
            # infrastructure failure; preflight must not turn an unavailable config into an ssh refusal.
            return None
        except TerminalPolicyUnavailable:
            # An unreadable profile policy is left to the owner, exactly as model preflight does.
            return None
        except Exception as exc:  # health: allow BLE001 -- a refused preflight is reported as status=error and never crashes the dispatcher
            return SshPreflightResult(status="error", reason=f"ssh profile settings unavailable: {exc}")
    if settings is None or not settings.remote_workspace_root:
        return None
    root = settings.remote_workspace_root
    if root == "/" or not root.startswith("/") or ".." in root.split("/"):
        return SshPreflightResult(status="error", reason=f"invalid ssh_remote_workspace_root {root!r}")
    if settings.sync_files is not False:
        return SshPreflightResult(
            status="error", reason="ssh_remote_workspace_root requires ssh_sync_files: false",
        )
    if not settings.host or not settings.user:
        return SshPreflightResult(status="error", reason="ssh_host and ssh_user are not configured")
    from hermes_cli import kanban_db as _kb
    from terminal_backends.config import map_ssh_remote_workspace

    try:
        local_root = str(_kb.workspaces_root(board=board))
    except Exception as exc:  # health: allow BLE001 -- an unresolvable board root is a preflight error, never a dispatcher crash
        return SshPreflightResult(status="error", reason=f"cannot resolve kanban workspaces root: {exc}")
    remote = map_ssh_remote_workspace(str(workspace), remote_root=root, local_root=local_root)
    if remote is None:
        return SshPreflightResult(
            status="error",
            reason=f"workspace {workspace} is not mappable under {local_root} -> {root}",
        )
    fallback = settings.unreachable_fallback
    if not shutil.which("ssh"):
        return SshPreflightResult(
            status="error", remote_workspace=remote, reason="ssh binary not found on PATH", fallback=fallback,
        )
    cmd = preflight_argv(settings, remote, connect_timeout=connect_timeout)
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, stdin=subprocess.DEVNULL, check=False,
        )
    except subprocess.TimeoutExpired:
        status, reason = classify_ssh_failure(255, "", "", timed_out=True)
        return SshPreflightResult(status=status, remote_workspace=remote, reason=reason, fallback=fallback)
    except OSError as exc:
        return SshPreflightResult(
            status="unreachable", remote_workspace=remote, reason=f"failed to launch ssh: {exc}",
            fallback=fallback,
        )
    stdout = result.stdout or ""
    stderr = result.stderr or ""
    if result.returncode == 0 and "ACER_SSH_OK" in stdout:
        return SshPreflightResult(status="ok", remote_workspace=remote, fallback=fallback)
    if result.returncode == 0:
        return SshPreflightResult(
            status="error", remote_workspace=remote,
            reason="ssh preflight returned without the ACER_SSH_OK marker", fallback=fallback,
        )
    status, reason = classify_ssh_failure(result.returncode, stdout, stderr)
    return SshPreflightResult(status=status, remote_workspace=remote, reason=reason, fallback=fallback)
