"""Teardown of processes a gateway/kanban test spawned, and the reaper that finds them.

Two leaks (card t_e5c2c456, root-cause report t_ea713754):

* a probe SIGKILLed by a ``subprocess`` timeout runs no Python ``finally``, so the
  ``gateway.run`` child its ``daemon()`` context manager owned survived as an orphan —
  the probe's daemon now arms a Linux parent-death signal, and probes run in their own
  process group that a timeout kills whole;
* a detached on-demand gateway whose env was rebuilt from an allowlist (a faked HOME, no
  attempt temp root in any path variable) outlived pytest, invisible to the session
  reaper's ``HERMES_HOME`` scan — the runner's per-file attempt marker now rides rebuilt
  child envs and both reapers key on it.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.waiting import wait_until

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pid_alive(pid: int) -> bool:
    """POSIX liveness probe (``PermissionError`` means the pid exists)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill_quietly(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _wait_env_visible(pid: int, name: str, value: str) -> None:
    """Wait until the child's exec'd environment is readable with ``name=value``."""
    import psutil

    def _visible() -> bool:
        try:
            return psutil.Process(pid).environ().get(name) == value
        except (psutil.Error, OSError):
            return False

    wait_until(_visible, timeout=10, what=f"{name} in pid {pid}'s environment")


@pytest.mark.platforms("linux")  # PR_SET_PDEATHSIG
@pytest.mark.live_system_guard_bypass  # real signal delivery to a reparented grandchild
def test_daemon_child_dies_with_the_probe_that_spawned_it(tmp_path):
    """The pre-fix probe spawned ``gateway.run`` with no death signal: SIGKILLing the probe
    (a ``subprocess.run(timeout=...)`` expiry) skipped the daemon's ``finally`` and the
    gateway survived. The probe's own daemon spawn must die with it."""
    out = tmp_path / "pids.json"
    driver = tmp_path / "probe_driver.py"
    driver.write_text(textwrap.dedent(f"""
        import json, subprocess, sys, time
        from pathlib import Path

        sys.path.insert(0, {str(REPO_ROOT)!r})
        try:
            from tests.gateway.fixtures.local_recovery_probe import daemon_popen_kwargs
            spawn_kwargs = daemon_popen_kwargs()
        except ImportError:  # pre-fix tree: the probe spawned with no death signal
            spawn_kwargs = {{}}
        daemon = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], **spawn_kwargs)
        # A sibling this probe spawned WITHOUT the daemon kwargs: it stays in the same group
        # and must outlive the probe, so the death signal (not a group kill) is what ends the
        # daemon child.
        control = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        Path({str(out)!r}).write_text(json.dumps({{"daemon": daemon.pid, "control": control.pid}}), encoding="utf-8")
        time.sleep(600)
    """).lstrip(), encoding="utf-8")
    probe = subprocess.Popen([sys.executable, str(driver)], start_new_session=True)
    daemon_pid = control_pid = None
    try:
        wait_until(out.exists, timeout=20, what="probe driver to report its children")
        pids = json.loads(out.read_text(encoding="utf-8"))
        daemon_pid, control_pid = pids["daemon"], pids["control"]
        assert _pid_alive(daemon_pid) and _pid_alive(control_pid)
        # Kill only the probe pid, as an inner subprocess timeout did.
        os.kill(probe.pid, signal.SIGKILL)
        probe.wait(timeout=10)
        wait_until(lambda: not _pid_alive(daemon_pid), timeout=5,
                   what="the daemon child to die with its probe (PR_SET_PDEATHSIG)")
        assert _pid_alive(control_pid), "only the daemon child carries the death signal"
    finally:
        try:
            os.killpg(probe.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        probe.wait(timeout=10)
        for pid in (daemon_pid, control_pid):
            if pid and _pid_alive(pid):
                _kill_quietly(pid)


def test_daemon_managed_child_runs_normally_and_exits_clean(tmp_path):
    """Positive control: the death-signal kwargs are transparent to an ordinary child."""
    from tests.gateway.fixtures.local_recovery_probe import daemon_popen_kwargs

    proc = subprocess.Popen([sys.executable, "-c", "print('daemon-ok')"], stdout=subprocess.PIPE, text=True,
                            **daemon_popen_kwargs())
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 0 and out.strip() == "daemon-ok"


@pytest.mark.platforms("posix")  # psutil env scan + SIGTERM
def test_session_reaper_kills_a_detached_child_named_only_by_the_attempt_marker(tmp_path, monkeypatch):
    """A rebuilt-env child (faked HOME outside every pytest temp root, no path variable left
    pointing at the attempt) is still found by ``HERMES_TEST_ATTEMPT`` at pytest exit."""
    from tests import conftest

    marker = str(tmp_path / "attempt-root")
    fake_home = tmp_path / "fake-home"
    fake_home.mkdir()
    (fake_home / ".hermes").mkdir()
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)"],
        env={"PATH": os.environ.get("PATH", ""), "HOME": str(fake_home),
             "HERMES_HOME": str(fake_home / ".hermes"), "HERMES_TEST_ATTEMPT": marker},
        start_new_session=True,
    )
    try:
        monkeypatch.setenv("HERMES_TEST_ATTEMPT", marker)
        monkeypatch.setenv("HERMES_TEST_SANDBOX_HOME", str(tmp_path / "sandbox-home"))
        _wait_env_visible(child.pid, "HERMES_TEST_ATTEMPT", marker)
        config = SimpleNamespace(_tmp_path_factory=SimpleNamespace(_basetemp=str(tmp_path / "basetemp")))
        reaped = conftest._reap_session_hermes_processes(config)
        assert child.pid in reaped, reaped
        # A direct child stays a zombie until reaped here, so poll() (not kill(0)) is the signal.
        wait_until(lambda: child.poll() is not None, timeout=5,
                   what="the attempt-marker child to be terminated by the reaper")
        assert child.returncode != 0
    finally:
        if _pid_alive(child.pid):
            _kill_quietly(child.pid)
        child.wait(timeout=10)


@pytest.mark.platforms("posix")
def test_session_reaper_leaves_processes_of_another_attempt_alone(tmp_path, monkeypatch):
    """Positive control: the marker scopes the sweep — another attempt's detached child (or
    any non-test process naming no attempt root) is never signalled."""
    from tests import conftest

    other_marker = str(tmp_path / "someone-elses-attempt")
    other_home = tmp_path / "other-home"
    other_home.mkdir()
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)"],
        env={"PATH": os.environ.get("PATH", ""), "HOME": str(other_home),
             "HERMES_HOME": str(other_home / ".hermes"), "HERMES_TEST_ATTEMPT": other_marker},
        start_new_session=True,
    )
    try:
        _wait_env_visible(child.pid, "HERMES_TEST_ATTEMPT", other_marker)
        monkeypatch.setenv("HERMES_TEST_ATTEMPT", str(tmp_path / "this-attempt"))
        monkeypatch.setenv("HERMES_TEST_SANDBOX_HOME", str(tmp_path / "sandbox-home"))
        config = SimpleNamespace(_tmp_path_factory=SimpleNamespace(_basetemp=str(tmp_path / "basetemp")))
        reaped = conftest._reap_session_hermes_processes(config)
        assert child.pid not in reaped
        assert _pid_alive(child.pid)
    finally:
        if _pid_alive(child.pid):
            _kill_quietly(child.pid)
        child.wait(timeout=10)
