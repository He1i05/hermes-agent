"""Acer test offload for ``scripts/run_tests_parallel.py`` (D4 contract, design t_ae40f826).

Heavy pytest files can execute on the Acer laptop (x86_64, 4 cores, 3.5 GiB per-job cgroup)
instead of on the Pi. The mechanism is opt-in and transparent:

* ``HERMES_TEST_ACER=off`` (default) — the runner is byte-identical to a build without this
  module: no ``acer-run`` call, no ssh, no note.
* ``HERMES_TEST_ACER=auto`` — eligible files run on the Acer; any unavailable / busy /
  unreachable / ineligible / failed remote attempt falls back to one bounded Pi-local run of
  that file under the runner's normal Pi ceiling (D2 I4) and shape.
* ``HERMES_TEST_ACER=require`` — eligible files must run on the Acer; the first condition that
  would need the fallback fails the run with exit ``69`` (never a silent Pi-local run).
  ``--acer off|auto|require`` on ``scripts/run_tests_parallel.py`` is the same switch.

Per runner: one ``acer-run status --json`` probe (<= 4 s), one ``--sync-dir <repo_root>`` push
into the named workdir ``hermes-tests-<task_id|pid>`` plus one ``uv sync --frozen`` there, one
``acer-run exec`` per file (``--wait-lock 0``: a busy Acer signals exit 75 instead of queueing),
and one named-workdir cleanup at the end. No ``--sync-back`` and no ``--pass-env``: secrets
never reach the Acer. Output keeps the pytest shape ``_parse_pytest_summary`` already reads, so
the retry/flake loop is untouched (a remote failure that reached pytest is a test failure, not
an offload failure; infrastructure exits 69/75/124/125/126/255 fall back).

Eligibility matrix (role x job class -> Acer or Pi)
---------------------------------------------------

=============================================  ============================================  ==============================================
Role                                           Job class                                     Runs on
=============================================  ============================================  ==============================================
builder / scout / reviewer                     scratch kanban card, ``ACER-ELIGIBLE: yes``,  Acer overflow when ``kanban.acer_overflow``
                                               no deny token                                 is enabled (Gate G1), else Pi
builder / scout / reviewer                     scratch/worktree test run:                    Acer, with a bounded Pi-local fallback when
                                               ``HERMES_TEST_ACER=auto|require``,            Acer is offline/busy/unreachable
                                               ``HERMES_KANBAN_WORKSPACE`` set, file under
                                               ``tests/``, no deny token, no secret checkout
wiki-keeper / default / any other role         any                                           Pi only (role not in ``_ALLOWED_ROLES``)
any role                                       kanban worktree/dir card without the marker   Pi only (scratch-only card gate)
any role                                       test run outside a scratch/worktree            Pi only (no ``HERMES_KANBAN_WORKSPACE``)
any role                                       test file with a deny token or outside         Pi only (deny-token list / tests-only)
                                               ``tests/``
any role                                       secret-bearing checkout (``.env`` file, or     Pi only
                                               ``.hermes/`` beyond the repo launcher shims)
=============================================  ============================================  ==============================================

The constants are imported from ``hermes_cli.kanban_acer_overflow`` (single source: the 18
``_DENY_TOKENS``, ``_ALLOWED_ROLES``, ``_MARKER_ELIGIBLE``); nothing is copied here.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

MODE_OFF = "off"
MODE_AUTO = "auto"
MODE_REQUIRE = "require"
VALID_MODES = (MODE_OFF, MODE_AUTO, MODE_REQUIRE)

# D4 numbers: bounded probe, 600 s per-file remote timeout, 3584 MiB / 150% / 256 tasks per job.
DEFAULT_TIMEOUT_SECONDS = 600.0
PROBE_TIMEOUT_SECONDS = 4.0
PREPARE_TIMEOUT_SECONDS = 420.0
CLEANUP_TIMEOUT_SECONDS = 90.0
REMOTE_MEMORY_MB = 3584
REMOTE_CPU_QUOTA = 150
REMOTE_TASKS_MAX = 256
REMOTE_NICE = 10
REMOTE_IO_WEIGHT = 100
REMOTE_NAMED_ROOT = "/srv/hermes-work/named"
REMOTE_PYTHON = "3.14"
REMOTE_ENV_PREFIX = "TZ=UTC LANG=C.UTF-8 PYTHONHASHSEED=0"
_REMOTE_PYTEST = ".venv/bin/python -m pytest"

# acer-run / job exit codes: the remote file never produced a pytest result -> local fallback.
EXIT_UNREACHABLE = 69
EXIT_BUSY = 75
EXIT_TIMEOUT = 124
REQUIRE_EXIT = EXIT_UNREACHABLE
_REMOTE_INFRA_EXITS = {
    EXIT_UNREACHABLE: "acer-unreachable",
    EXIT_BUSY: "acer-busy",
    EXIT_TIMEOUT: "acer-timeout",
    125: "acer-remote-error",
    126: "acer-remote-error",
    255: "acer-remote-error",
}
_OUTPUT_REASONS: tuple[tuple[str, str], ...] = (
    ("acer-run: Acer unreachable", "acer-unreachable"),
    ("lock contention", "acer-busy"),
    ("rsync push failed", "acer-sync-failed"),
    ("No module named pytest", "acer-interpreter"),
    ("No module named 'pytest'", "acer-interpreter"),
    ("Connection refused", "acer-unreachable"),
    ("Connection timed out", "acer-unreachable"),
    ("Permission denied (publickey", "acer-unreachable"),
    ("ssh: connect to host", "acer-unreachable"),
)
_LATCHED_REASONS = frozenset({"acer-unreachable", "acer-busy", "acer-timeout", "acer-interpreter"})

_rules: Any = None


def _overflow_rules() -> Any:
    """Load the single-source eligibility constants (lazy: a standalone runner copy has no repo)."""
    global _rules
    if _rules is None:
        from hermes_cli import kanban_acer_overflow as rules

        _rules = rules
    return _rules


def acer_mode(env: Optional[Mapping[str, str]] = None) -> str:
    """Normalized ``HERMES_TEST_ACER``: ``off`` (default), ``auto`` or ``require``."""
    raw = (os.environ if env is None else env).get("HERMES_TEST_ACER", "")
    value = raw.strip().lower()
    return value if value in VALID_MODES else MODE_OFF


def acer_timeout(env: Optional[Mapping[str, str]] = None) -> float:
    """Effective per-file remote timeout: ``HERMES_TEST_ACER_TIMEOUT`` or 600 s."""
    raw = (os.environ if env is None else env).get("HERMES_TEST_ACER_TIMEOUT", "")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_TIMEOUT_SECONDS


def acer_bin(env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Locate the ``acer-run`` CLI: ``HERMES_TEST_ACER_BIN`` override, then ``PATH``."""
    environ = os.environ if env is None else env
    override = environ.get("HERMES_TEST_ACER_BIN", "").strip()
    if override:
        return override if os.access(override, os.X_OK) else None
    return shutil.which("acer-run", path=environ.get("PATH", ""))


@dataclass(frozen=True)
class ProbeResult:
    """One bounded ``acer-run status --json`` sample."""

    available: bool
    reason: str = ""
    endpoint: str = ""
    active_units: str = ""
    lease_active: str = ""
    load: str = ""
    mem_avail_mb: Optional[int] = None


def acer_probe(
    env: Optional[Mapping[str, str]] = None,
    timeout: float = PROBE_TIMEOUT_SECONDS,
) -> ProbeResult:
    """One ``acer-run status --json`` probe, hard-capped at *timeout* seconds.

    Unreachable, an error exit, invalid JSON or a timeout is unavailable. A held idle-poweroff
    lease (``lease_active: yes``) does not block jobs; a running ``hermes-job-*`` unit means a
    job is already on the Acer -> busy.

    ``lock_free`` from ``acer-run status`` is deliberately NOT used: the status script probes
    ``/run/lock/acer-hermes.lock`` with ``sudo -n flock`` as the SSH user, and under
    ``NoNewPrivileges=yes`` on the Acer that sudo is refused, so the field reads ``no`` even on
    an idle host (verified live 2026-12-29). The exclusive admission lock
    (``/run/acer-hermes/acer-hermes-job.lock``) is tested authoritatively by the first
    ``acer-run exec --wait-lock 0``: exit 75 signals busy and the session latches ``acer-busy``.
    """
    binary = acer_bin(env)
    if not binary:
        return ProbeResult(available=False, reason="acer-run-missing")
    try:
        proc = subprocess.run(
            [binary, "status", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ProbeResult(available=False, reason="acer-probe-timeout")
    except OSError as exc:
        return ProbeResult(available=False, reason=f"acer-run-error:{exc.__class__.__name__}")
    if proc.returncode != 0:
        return ProbeResult(available=False, reason="acer-unreachable")
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        return ProbeResult(available=False, reason="acer-probe-invalid")
    active_units = str(data.get("active_units", "") or "").strip()
    lease_active = str(data.get("lease_active", "") or "").strip().lower()
    load = str(data.get("load", "") or "").strip()
    try:
        mem_avail = int(str(data.get("mem_avail_mb", "") or "").strip())
    except ValueError:
        mem_avail = None
    busy = bool(active_units)
    return ProbeResult(
        available=not busy,
        reason="acer-busy" if busy else "",
        endpoint=str(data.get("endpoint", "") or ""),
        active_units=active_units,
        lease_active=lease_active,
        load=load,
        mem_avail_mb=mem_avail,
    )


# A repo checkout may carry the git-ignored ``.hermes/bin/{hermes,hermes-acp}`` launcher shims
# installed by the checkout bootstrap; those two scripts hold no credentials. Any other entry
# under a repo-local ``.hermes/`` (``.env``, ``config.yaml``, ``auth.json``, ``state.db``, ...)
# stays a secret-bearing checkout.
_HERMES_LAUNCHER_SHIMS = frozenset({"bin/hermes", "bin/hermes-acp"})


def _hermes_dir_is_secret(root: Path) -> bool:
    """True when ``root/.hermes`` exists and holds anything beyond the two launcher shims."""
    hermes_dir = root / ".hermes"
    if hermes_dir.is_symlink() or hermes_dir.is_file():
        return True
    if not hermes_dir.exists():
        return False
    if not hermes_dir.is_dir():
        return True
    for entry in hermes_dir.rglob("*"):
        if entry.is_dir() and not entry.is_symlink():
            continue
        if entry.relative_to(hermes_dir).as_posix() not in _HERMES_LAUNCHER_SHIMS:
            return True
    return False


def run_eligibility(repo_root: Path | str, env: Optional[Mapping[str, str]] = None) -> tuple[bool, str]:
    """Run-level predicates: explicit opt-in, role allowlist, scratch/worktree, no secrets."""
    environ = os.environ if env is None else env
    if acer_mode(environ) == MODE_OFF:
        return False, "acer-off"
    try:
        allowed_roles = _overflow_rules()._ALLOWED_ROLES
    except ImportError:
        return False, "rules-unavailable"
    role = environ.get("HERMES_PROFILE", "").strip()
    if role and role not in allowed_roles:
        return False, f"role-{role}"
    if not environ.get("HERMES_KANBAN_WORKSPACE", "").strip():
        return False, "not-scratch"
    root = Path(repo_root)
    if not (root / "tests").is_dir():
        return False, "not-tests-root"
    if _hermes_dir_is_secret(root):
        return False, "secret-dir:.hermes"
    if (root / ".env").exists():
        return False, "secret-file:.env"
    return True, ""


def acer_eligible_file(path: Path | str, repo_root: Path | str) -> tuple[bool, str]:
    """Per-file predicates: under ``tests/``, and no deny token in its path or text."""
    root = Path(repo_root).resolve()
    target = Path(path)
    if not target.is_absolute():
        target = root / target
    try:
        rel = target.resolve().relative_to(root)
    except ValueError:
        return False, "outside-tests"
    if not rel.parts or rel.parts[0] != "tests":
        return False, "outside-tests"
    try:
        rules = _overflow_rules()
    except ImportError:
        return False, "rules-unavailable"
    rel_text = rel.as_posix()
    for token in rules._DENY_TOKENS:
        if token in rel_text:
            return False, f"deny-token:{token}"
    try:
        text = target.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return False, "unreadable"
    for token in rules._DENY_TOKENS:
        if token in text:
            return False, f"deny-token:{token}"
    return True, ""


def preflight(
    mode: str,
    repo_root: Path | str,
    env: Optional[Mapping[str, str]] = None,
) -> tuple[bool, str, Optional[ProbeResult]]:
    """Run-level availability check (eligibility + one probe); ``require`` exits 69 if false.

    Returns ``(ok, reason, probe)``; the caller hands *probe* to ``AcerOffloadSession`` so a run
    takes exactly one bounded ``acer-run status --json`` probe.
    """
    if mode == MODE_OFF:
        return False, "acer-off", None
    environ = os.environ if env is None else env
    ok, reason = run_eligibility(repo_root, environ)
    if not ok:
        return False, reason, None
    probe = acer_probe(environ)
    if not probe.available:
        return False, probe.reason or "acer-unavailable", probe
    return True, "", probe


def start_session(
    mode: str,
    repo_root: Path | str,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[AcerOffloadSession]:
    """Resolve the run's offload session after discovery (``None`` when mode is off).

    One ``preflight`` (eligibility + one probe) feeds the session's ``initial_probe`` so a run
    takes a single bounded probe. Prints the one mode/unavailable line. In ``require`` mode an
    unavailable Acer prints one error line and raises ``SystemExit(69)``: the runner never falls
    back to a Pi-local run.
    """
    if mode == MODE_OFF:
        return None
    ok, reason, probe = preflight(mode, repo_root, env)
    if not ok and mode == MODE_REQUIRE:
        print(
            f"error: HERMES_TEST_ACER=require: Acer offload unavailable ({reason})",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(REQUIRE_EXIT)
    session = AcerOffloadSession(repo_root, mode, env=env, initial_probe=probe)
    if ok:
        print(
            f"▶ acer offload: mode={mode} "
            "(eligible files run on the Acer; Pi-local fallback otherwise)",
            flush=True,
        )
    else:
        print(
            f"note: acer offload enabled ({mode}) but unavailable ({reason}); running locally",
            flush=True,
        )
    return session


@dataclass(frozen=True)
class AcerAttempt:
    """One file's offload outcome: remote result, Pi-local fallback, or require failure."""

    where: str  # "acer" | "pi-local" | "acer-required"
    rc: int = 0
    output: str = ""
    elapsed: float = 0.0
    reason: str = ""


def _workdir_name(env: Mapping[str, str]) -> str:
    """Named workdir ``hermes-tests-<task_id|pid>`` (acer-run NAME_RE: 1-80 of [A-Za-z0-9._-])."""
    task = env.get("HERMES_KANBAN_TASK", "").strip()
    tag = re.sub(r"[^A-Za-z0-9._-]", "-", task)[:60] if task else str(os.getpid())
    return f"hermes-tests-{tag}"


def _remote_workdir(workdir_name: str) -> str:
    return f"{REMOTE_NAMED_ROOT}/{workdir_name}"


def _pytest_payload(workdir_name: str, rel_file: str, pytest_args: list[str]) -> str:
    """Remote shell script: pytest *rel_file* inside the synced named workdir (quoted argv)."""
    args = shlex.join([rel_file, *pytest_args]) if pytest_args else shlex.quote(rel_file)
    return f"cd {shlex.quote(_remote_workdir(workdir_name))} && {REMOTE_ENV_PREFIX} {_REMOTE_PYTEST} {args}"


def _prepare_payload() -> str:
    """Remote shell script: build the Acer x86_64 test env from the synced checkout's lock."""
    return (
        f"uv sync --frozen --group dev --group test --python {REMOTE_PYTHON} >/dev/null 2>&1 "
        f"&& {_REMOTE_PYTEST} --version"
    )


def _exec_argv(
    binary: str,
    *,
    workdir_name: str,
    payload: str,
    timeout: float,
    sync_dir: Optional[Path] = None,
) -> list[str]:
    """``acer-run exec`` argv with the D4 job limits and ``--wait-lock 0`` (busy -> exit 75)."""
    argv = [
        binary,
        "exec",
        "--require-acer",
        "--workdir-name",
        workdir_name,
        "--memory-mb",
        str(REMOTE_MEMORY_MB),
        "--cpu-quota",
        str(REMOTE_CPU_QUOTA),
        "--tasks-max",
        str(REMOTE_TASKS_MAX),
        "--nice",
        str(REMOTE_NICE),
        "--io-weight",
        str(REMOTE_IO_WEIGHT),
        "--wait-lock",
        "0",
        "--timeout",
        str(int(timeout)),
    ]
    if sync_dir is not None:
        argv += ["--sync-dir", str(sync_dir)]
    argv += ["--", payload]
    return argv


def _run_cmd(argv: list[str], timeout: float) -> tuple[int, str, float]:
    """Run an acer-run argv, capturing merged output; timeout is exit 124, missing is 69."""
    started = time.monotonic()
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return proc.returncode, (proc.stdout or "") + (proc.stderr or ""), time.monotonic() - started
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        return EXIT_TIMEOUT, out + f"\n(acer-run timed out after {timeout:.0f}s)\n", time.monotonic() - started
    except OSError as exc:
        return EXIT_UNREACHABLE, f"acer-run: {exc}\n", time.monotonic() - started


def _remote_failure_reason(rc: int, output: str) -> str:
    """Why the remote attempt produced no pytest result ("" when pytest ran and returned *rc*)."""
    if rc == 0:
        return ""
    if rc in _REMOTE_INFRA_EXITS:
        return _REMOTE_INFRA_EXITS[rc]
    if rc == 127:
        return "acer-interpreter"
    for marker, reason in _OUTPUT_REASONS:
        if marker in output:
            return reason
    return ""


class AcerOffloadSession:
    """One runner's Acer offload state: probe once, prepare once, per-file remote pytest.

    Bounded by construction: one probe, one sync/env build, one named workdir, one remote job at
    a time (``--wait-lock 0``), at most one remote attempt per file per run. An unreachable or
    busy Acer latches its reason for the rest of the run so every remaining file goes straight
    to the bounded Pi-local path with one note line each.
    """

    def __init__(
        self,
        repo_root: Path | str,
        mode: str,
        *,
        timeout: Optional[float] = None,
        env: Optional[Mapping[str, str]] = None,
        probe_fn: Optional[Callable[[], ProbeResult]] = None,
        run_fn: Optional[Callable[[list[str], float], tuple[int, str, float]]] = None,
        initial_probe: Optional[ProbeResult] = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.mode = mode
        self.env: Mapping[str, str] = os.environ if env is None else env
        self.timeout = acer_timeout(self.env) if timeout is None else float(timeout)
        self._probe_fn = probe_fn or (lambda: acer_probe(self.env))
        self._run_fn = run_fn or _run_cmd
        self.workdir_name = _workdir_name(self.env)
        self._lock = threading.Lock()
        # One Acer job at a time per runner: concurrent files (``-j N``) take turns on the Acer
        # instead of racing the exclusive admission lock, where the loser would get exit 75 and
        # latch ``acer-busy`` for the rest of the run. A foreign lock holder is still detected by
        # the per-exec ``--wait-lock 0`` (exit 75 -> one bounded Pi-local fallback).
        self._remote_lock = threading.Lock()
        self._probe: Optional[ProbeResult] = initial_probe
        self._prepared: Optional[str] = None  # None = not attempted, "" = ready, else reason
        self._attempted: set[str] = set()
        self._latched = ""
        self.offloaded = 0
        self.fallback = 0
        self.required_failure = False

    def summary_text(self) -> str:
        """Counters the runner prints on its Summary line (Gate G1 rollback input)."""
        return f"acer_offloaded={self.offloaded} acer_fallback={self.fallback}"

    def _relative_file(self, file: Path | str) -> Optional[str]:
        root = self.repo_root.resolve()
        target = Path(file)
        if not target.is_absolute():
            target = root / target
        try:
            rel = target.resolve().relative_to(root)
        except ValueError:
            return None
        return rel.as_posix()

    def _probe_once(self) -> ProbeResult:
        with self._lock:
            if self._probe is None:
                self._probe = self._probe_fn()
            probe = self._probe
        if not probe.available and not self._latched:
            self._latched = probe.reason or "acer-unavailable"
        return probe

    def _prepare_once(self) -> str:
        """Sync the checkout and build the Acer test env once per runner ("" when ready)."""
        with self._lock:
            if self._prepared is not None:
                return self._prepared
            binary = acer_bin(self.env)
            if not binary:
                self._prepared = "acer-run-missing"
                return self._prepared
            argv = _exec_argv(
                binary,
                workdir_name=self.workdir_name,
                payload=_prepare_payload(),
                timeout=min(PREPARE_TIMEOUT_SECONDS, self.timeout),
                sync_dir=self.repo_root,
            )
            rc, output, _ = self._run_fn(argv, min(PREPARE_TIMEOUT_SECONDS, self.timeout) + 150.0)
            if rc == 0:
                self._prepared = ""
            else:
                reason = _remote_failure_reason(rc, output) or "acer-prepare-failed"
                if reason in _LATCHED_REASONS:
                    self._latched = reason
                self._prepared = reason
            return self._prepared

    def _exec_file(self, rel_file: str, pytest_args: list[str], file_timeout: Optional[float]) -> tuple[int, str, float]:
        binary = acer_bin(self.env)
        if not binary:
            return EXIT_UNREACHABLE, "acer-run: not found\n", 0.0
        budget = self.timeout if not file_timeout or file_timeout <= 0 else min(self.timeout, float(file_timeout))
        budget = max(30.0, budget)
        argv = _exec_argv(
            binary,
            workdir_name=self.workdir_name,
            payload=_pytest_payload(self.workdir_name, rel_file, pytest_args),
            timeout=budget,
        )
        return self._run_fn(argv, budget + 150.0)

    def _fallback(self, rel_file: str, reason: str) -> AcerAttempt:
        with self._lock:
            self.fallback += 1
        if self.mode == MODE_REQUIRE:
            with self._lock:
                self.required_failure = True
            msg = (
                f"error: HERMES_TEST_ACER=require: Acer offload unavailable ({reason}) "
                f"for {rel_file}; refusing the Pi-local fallback\n"
            )
            return AcerAttempt(where="acer-required", rc=REQUIRE_EXIT, output=msg, reason=reason)
        print(f"note: acer offload skipped ({reason}) for {rel_file}; running locally", flush=True)
        return AcerAttempt(where="pi-local", reason=reason)

    def attempt_file(
        self,
        file: Path | str,
        pytest_args: list[str],
        *,
        file_timeout: Optional[float] = None,
    ) -> AcerAttempt:
        """Try *file* on the Acer; return the remote result or a bounded Pi-local fallback."""
        rel = self._relative_file(file)
        if rel is None:
            return self._fallback(str(file), "outside-tests")
        if rel in self._attempted:
            return self._fallback(rel, "acer-retry")
        ok, reason = run_eligibility(self.repo_root, self.env)
        if not ok:
            return self._fallback(rel, reason)
        ok, reason = acer_eligible_file(self.repo_root / rel, self.repo_root)
        if not ok:
            return self._fallback(rel, reason)
        with self._remote_lock:
            if self._latched:
                return self._fallback(rel, self._latched)
            with self._lock:
                self._attempted.add(rel)
            probe = self._probe_once()
            if not probe.available:
                return self._fallback(rel, self._latched or probe.reason or "acer-unavailable")
            prepared = self._prepare_once()
            if prepared:
                return self._fallback(rel, prepared)
            rc, output, elapsed = self._exec_file(rel, pytest_args, file_timeout)
            failure = _remote_failure_reason(rc, output)
            if failure:
                if failure in _LATCHED_REASONS:
                    with self._lock:
                        self._latched = failure
                return self._fallback(rel, failure)
            with self._lock:
                self.offloaded += 1
            return AcerAttempt(where="acer", rc=rc, output=output, elapsed=elapsed)

    def cleanup(self) -> None:
        """Best-effort removal of the named workdir (only when a sync/prepare was attempted)."""
        with self._lock:
            prepared = self._prepared
            binary = acer_bin(self.env)
        if prepared is None or not binary:
            return
        payload = f"rm -rf {shlex.quote(_remote_workdir(self.workdir_name))}"
        argv = [
            binary,
            "exec",
            "--require-acer",
            "--timeout",
            str(int(CLEANUP_TIMEOUT_SECONDS)),
            "--",
            payload,
        ]
        self._run_fn(argv, CLEANUP_TIMEOUT_SECONDS + 60.0)
