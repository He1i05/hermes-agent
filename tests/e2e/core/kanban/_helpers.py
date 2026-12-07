"""Real-process Kanban board harness: a scratch HOME/HERMES_HOME, the recording fake provider, and
the real ``hermes kanban`` CLI (dispatcher ticks spawn real ``hermes chat -q`` workers).

Nothing below imports the dispatcher: every board mutation goes through a child process and every
verdict is read back from ``kanban.db`` (tasks / task_runs / task_events rows) or the files on disk.
"""

from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from tests.fixtures.child_env import hermes_child_env

REPO = Path(__file__).resolve().parents[4]
PY = sys.executable

# Clocks shrunk through the documented env knobs, never by patching code.
FAST_ENV = {
    "HERMES_KANBAN_CRASH_GRACE_SECONDS": "0",
    "HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS": "0",
}


def wait_until(pred: Callable[[], Any], timeout: float, what: str, interval: float = 0.1) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        val = pred()
        if val:
            return val
        time.sleep(interval)
    raise AssertionError(f"timed out after {timeout:.0f}s waiting for {what}")


def pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)  # windows-footgun: ok — Linux-gated (module skips off Linux)
    except (ProcessLookupError, PermissionError):
        return False
    # A zombie child of ours still answers kill(0); /proc tells the truth.
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


# Systemd markers that would make a child believe it runs inside a unit. The suite itself often
# does (a kanban worker's own scope), so they are inherited and must be dropped for every child:
# ``gateway.systemd_scope.restart_safe_gateway_child_argv`` takes its scope-wrapping branch on
# ``INVOCATION_ID`` alone, and a transient ``hermes-worker-kanban-<task>-run-<n>.scope`` outlives
# the test on the LIVE user bus (the sweep only SIGKILLs recorded client pids). Scope wrapping has
# its own contract tests; the harness needs an unsupervized child, which is what a terminal or CI
# launcher produces anyway.
SUPERVISOR_MARKER_ENV = ("INVOCATION_ID", "JOURNAL_STREAM")


def _proc_environ(pid: int) -> dict[str, str]:
    """A live process's environment exactly as the OS reports it (empty when unreadable)."""
    try:
        raw = Path(f"/proc/{int(pid)}/environ").read_bytes()
    except OSError:
        return {}
    env: dict[str, str] = {}
    for item in raw.split(b"\0"):
        key, sep, value = item.partition(b"=")
        if sep and key:
            env[key.decode("utf-8", "replace")] = value.decode("utf-8", "replace")
    return env


def _proc_argv(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except OSError:
        return []
    return [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]


def _home_within_root(home: str, root: Path) -> bool:
    """Whether a *foreign* process's ``HERMES_HOME`` lies inside this board's root.

    Lexical first, and for a foreign path lexical only: resolving another install's home stats a
    tree that is not ours (`tests/home_io_guard` refuses the real home outright, and a stale
    gateway whose profile dir was deleted has no path to resolve), so teardown must answer "no"
    from the string alone. The board root itself is compared both as given and resolved, which
    covers a symlinked scratch root without touching the foreign home.
    """
    if not home:
        return False
    candidate = os.path.normpath(os.path.abspath(os.path.expanduser(home)))
    for base in (os.path.normpath(os.path.abspath(os.fspath(root))), os.path.realpath(os.fspath(root))):
        if candidate == base or candidate.startswith(base + os.sep):
            return True
    return False


def gateway_pids_under(root: Path) -> list[int]:
    """``gateway run`` processes whose ``HERMES_HOME`` is inside ``root``.

    The home is the key, never the argv alone: the live install's daemon carries the real
    ``HERMES_HOME`` and can therefore never match a scratch board's root.
    """
    if not sys.platform.startswith("linux"):
        return []
    found: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        if "gateway run" not in " ".join(_proc_argv(pid)):
            continue
        if _home_within_root(_proc_environ(pid).get("HERMES_HOME", ""), root):
            found.append(pid)
    return found


def _systemctl_user(*args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True,
                              timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return subprocess.CompletedProcess(args, returncode=1, stdout="", stderr="")


def owned_worker_scope_units(task_ids: Any) -> list[str]:
    """Loaded transient worker scopes that only THIS board's task ids can have created."""
    if not sys.platform.startswith("linux") or not task_ids:
        return []
    listed = _systemctl_user("list-units", "hermes-worker-kanban-*.scope", "--all", "--no-legend",
                             "--plain").stdout
    units = []
    for line in listed.splitlines():
        name = (line.split() or [""])[0]
        if name.endswith(".scope") and any(f"kanban-{tid}-run-" in name for tid in task_ids):
            units.append(name)
    return units


def scope_member_pids(unit: str) -> list[int]:
    """PIDs still inside a loaded scope's cgroup (empty when the unit or cgroup is gone)."""
    cgroup = _systemctl_user("show", "-p", "ControlGroup", "--value", unit).stdout.strip()
    if not cgroup:
        return []
    try:
        raw = (Path("/sys/fs/cgroup") / cgroup.lstrip("/") / "cgroup.procs").read_text(encoding="utf-8")
    except OSError:
        return []
    return [int(pid) for pid in raw.split() if pid.isdigit()]


# Unit names this harness is about to stop. ``tests/_fixtures/live_system_guard.py`` refuses a
# mutating ``systemctl`` verb against any ``hermes-*`` unit unless the test node lists it as owned;
# the conftest here hands the guard this very set.
_GUARD_OWNED_UNITS: set[str] = set()

# Every board built in this process, so a fixture finalizer can close it even when the test body
# never reached its ``finally`` (assertion failure, ``pytest.exit``, an aborted session).
_BOARDS: list[Board] = []


def guard_owned_units() -> set[str]:
    """The set the live-system guard must consult for units this harness owns and may stop."""
    return _GUARD_OWNED_UNITS


def close_all_boards() -> None:
    """Close every board built in this process, attempting all of them before raising the first error."""
    failures: list[Exception] = []
    for board in _BOARDS:
        try:
            board.close()
        except Exception as exc:  # one board's teardown must not skip the others'
            failures.append(exc)
    if failures:
        raise failures[0]


@dataclass
class Board:
    """One isolated Kanban install driven only through real child processes."""

    root: Path
    base_url: str
    extra_config: str = ""
    env_extra: dict[str, str] = field(default_factory=dict)
    spawned_pids: set[int] = field(default_factory=set)
    task_ids: set[str] = field(default_factory=set)
    _closed: bool = False

    def __post_init__(self) -> None:
        self.home = self.root / "home"
        self.hermes_home = self.home / ".hermes"
        self.hermes_home.mkdir(parents=True, exist_ok=True)
        (self.hermes_home / "config.yaml").write_text(
            "model:\n"
            "  provider: custom\n"
            f"  base_url: {self.base_url}\n"
            "  default: fake-model\n"
            "  context_length: 128000\n"
            "agent:\n"
            "  api_max_retries: 1\n"
            "updates:\n"
            "  check: false\n"
            # A daemon a worker cold-starts must not outlive the test that caused it, even when
            # teardown never runs (a SIGTERM mid-test): a bounded idle window reaps it. It must stay
            # well clear of the client's cold-start+attach grace, though: this suite's boards disable
            # the embedded dispatcher, so the gateway's only claim on life during startup is the idle
            # window itself. Boards that configure `gateway:` themselves keep theirs.
            + ("" if "gateway:" in self.extra_config
               else "gateway:\n  unmanaged_idle_exit_seconds: 120\n")
            # Workers run inside the profile's owner daemon; its embedded dispatcher would race
            # the explicit ticks these tests count. A test that wants it brings its own block.
            + ("" if "kanban:" in self.extra_config else "kanban:\n  dispatch_in_gateway: false\n")
            + self.extra_config,
            encoding="utf-8",
        )
        (self.hermes_home / ".env").write_text("OPENAI_API_KEY=sk-fake-e2e\n", encoding="utf-8")
        # Workers run with cwd=<task workspace>; the wrapper pins THIS checkout on the path.
        self.hermes_bin = self.root / "hermes-bin"
        self.hermes_bin.write_text(
            "#!/bin/sh\n"
            f"PYTHONPATH={REPO} exec {PY} -m hermes_cli.main \"$@\"\n", encoding="utf-8")
        self.hermes_bin.chmod(0o755)
        _BOARDS.append(self)

    # env / processes -------------------------------------------------------
    def env(self) -> dict[str, str]:
        env = hermes_child_env(lambda k: not k.startswith("HERMES_") and not k.endswith(("_API_KEY", "_TOKEN")))
        env.pop("PYTEST_CURRENT_TEST", None)
        for marker in SUPERVISOR_MARKER_ENV:
            env.pop(marker, None)
        env.update({
            "HOME": str(self.home), "HERMES_HOME": str(self.hermes_home),
            "HERMES_BIN": str(self.hermes_bin), "PYTHONPATH": str(REPO),
            "NO_COLOR": "1", "TERM": "dumb",
            # Children keep pytest's PYTEST_VERSION, which arms the live-DB guard against the scratch
            # HOME's own state.db; the whole tree is under ``root`` (asserted below), so let workers
            # open their real session store.
            "HERMES_STATE_DB_GUARD_BYPASS": "1",
            **FAST_ENV, **self.env_extra,
        })
        assert env["HERMES_HOME"].startswith(str(self.root))
        return env

    def cli(self, *args: str, timeout: float = 90.0, check: bool = True) -> subprocess.CompletedProcess:
        proc = subprocess.run(
            [PY, "-m", "hermes_cli.main", "kanban", *args], cwd=str(self.root), env=self.env(),
            capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
            check=False,
        )
        if check and proc.returncode != 0:
            raise AssertionError(f"kanban {' '.join(args)} rc={proc.returncode}\n{proc.stdout}\n{proc.stderr}")
        return proc

    def cli_json(self, *args: str, **kw: Any) -> Any:
        out = self.cli(*args, "--json", **kw).stdout
        return json.loads(out[out.index("{"):] if "{" in out else out)

    def create(self, title: str, *extra: str) -> str:
        tid = self.cli_json("create", title, "--assignee", "default", *extra)["id"]
        self.task_ids.add(tid)
        return tid

    def dispatch(self, *extra: str) -> dict:
        res = self.cli_json("dispatch", *extra)
        for tid in [s["task_id"] for s in res.get("spawned", [])]:
            self.task_ids.add(tid)
            pid = self.task(tid)["worker_pid"]
            if pid:
                self.spawned_pids.add(int(pid))
        return res

    def kill_workers(self) -> None:
        for pid in list(self.spawned_pids):
            try:
                os.kill(pid, signal.SIGKILL)  # windows-footgun: ok — Linux-gated (module skips off Linux)
            except (ProcessLookupError, PermissionError):
                pass

    def close(self) -> None:
        """Unconditional teardown, safe on a failed (or half-run) test.

        Three layers, each keyed on THIS board so it can never reach production: the client pids the
        harness recorded, any transient worker scope its own task ids created, and any cold-started
        ``gateway run`` whose ``HERMES_HOME`` lives under this board's root. ``kill_workers`` alone
        leaves the worker's detached gateway (and, under systemd, its scope) behind — the leak that
        held a scratch gateway up for 22h.
        """
        if self._closed:
            return
        self._closed = True
        self._kill_workers_and_scopes()
        self._kill_own_gateways()

    def _own_task_ids(self) -> set[str]:
        ids = set(self.task_ids)
        try:
            ids.update(row["id"] for row in self._q("SELECT id FROM tasks"))
        except sqlite3.Error:
            pass
        return ids

    def _kill_workers_and_scopes(self) -> None:
        self.kill_workers()
        for unit in owned_worker_scope_units(self._own_task_ids()):
            members = scope_member_pids(unit)
            homes = [_proc_environ(pid).get("HERMES_HOME", "") for pid in members]
            if members and not any(_home_within_root(h, self.root) for h in homes):
                continue  # a unit of the same name that is not this board's: never stop it
            _GUARD_OWNED_UNITS.add(unit)  # the live-system guard refuses hermes-* units otherwise
            _systemctl_user("stop", unit)

    def _kill_own_gateways(self) -> None:
        for pid in gateway_pids_under(self.root):
            try:
                os.kill(pid, signal.SIGTERM)  # windows-footgun: ok — Linux-gated (module skips off Linux)
            except (ProcessLookupError, PermissionError):
                continue
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and pid_alive(pid):
                time.sleep(0.05)
            if pid_alive(pid):
                try:
                    os.kill(pid, signal.SIGKILL)  # windows-footgun: ok — Linux-gated
                except (ProcessLookupError, PermissionError):
                    pass

    # state readback --------------------------------------------------------
    @property
    def db_path(self) -> Path:
        return self.hermes_home / "kanban.db"

    def _q(self, sql: str, args: tuple = ()) -> list[dict]:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql, args).fetchall()]
        finally:
            conn.close()

    def task(self, tid: str) -> dict:
        rows = self._q("SELECT * FROM tasks WHERE id = ?", (tid,))
        assert rows, f"task {tid} row is gone"
        return rows[0]

    def tasks(self) -> list[dict]:
        return self._q("SELECT * FROM tasks ORDER BY created_at, id")

    def runs(self, tid: str) -> list[dict]:
        return self._q("SELECT * FROM task_runs WHERE task_id = ? ORDER BY id", (tid,))

    def events(self, tid: str, kind: Optional[str] = None) -> list[dict]:
        rows = self._q("SELECT * FROM task_events WHERE task_id = ? ORDER BY id", (tid,))
        for r in rows:
            try:
                r["payload"] = json.loads(r.get("payload") or "null")
            except (TypeError, ValueError):
                pass
        return [r for r in rows if kind is None or r["kind"] == kind]

    def worker_log(self, tid: str) -> str:
        hits = list(self.hermes_home.rglob(f"{tid}.log"))
        return hits[0].read_text(encoding="utf-8", errors="replace") if hits else ""

    def wait_worker_exit(self, tid: str, pid: int, timeout: float = 180.0) -> None:
        # The bound exists to fail fast on a genuinely hung worker, not to time a busy host: a
        # worker's first act is waiting for a cold-started gateway on a scratch home (seen >90s on a
        # loaded CI box/SD card before its first turn), and a runner that is not quiet is normal.
        wait_until(lambda: not pid_alive(pid), timeout,
                   f"worker {pid} of {tid} to exit; log tail:\n{self.worker_log(tid)[-2000:]}")

    def diag(self, tid: str) -> str:
        return (f"task={json.dumps(self.task(tid), default=str)[:1500]}\n"
                f"runs={json.dumps(self.runs(tid), default=str)[:2500]}\n"
                f"events={[(e['kind'], e['payload']) for e in self.events(tid)][-15:]}\n"
                f"log tail:\n{self.worker_log(tid)[-2500:]}")
