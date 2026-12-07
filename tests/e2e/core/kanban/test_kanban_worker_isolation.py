"""The kanban e2e harness must stay off the live user bus, and its teardown must be unconditional.

Field failure (2026-12-07): this suite runs inside a kanban worker's own systemd scope, so
``INVOCATION_ID`` was inherited by every spawned dispatcher. ``gateway.systemd_scope`` then wrapped
each worker in a real transient ``hermes-worker-kanban-<task>-run-<n>.scope`` on the LIVE user bus,
where ``--collect`` only reaps an empty cgroup: a cold-started gateway inside it kept the scope
loaded for 22 hours after the test had finished. The harness fixes are pinned here:

* children never look like a systemd unit, so the spawn path takes its in-process branch;
* ``Board.close()`` kills only the gateways whose ``HERMES_HOME`` is this board's own.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.e2e.core.kanban._helpers import Board, _proc_argv, gateway_pids_under, pid_alive, wait_until

pytestmark = [
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc scanning"),
    # The lookalikes below are this test's own children: it spawns them, finds them by
    # HERMES_HOME and reaps them.
    pytest.mark.spawns_gateway_lookalike,
]

# Prints the spawn mode the real dispatcher would get in that environment, without launching
# anything: a scope argv is only *built* here, never executed.
_SCOPE_PROBE = (
    "import sys\n"
    "from gateway.systemd_scope import restart_safe_gateway_child_argv\n"
    "d = restart_safe_gateway_child_argv(\n"
    "    [sys.executable, '-c', 'pass'], unit_suffix='kanban-t_0000dead-run-1',\n"
    "    require_restart_safe_scope=True, outlives_parent=True)\n"
    "print(d.mode)\n"
)


def _scope_mode(env: dict[str, str]) -> str:
    proc = subprocess.run([sys.executable, "-c", _SCOPE_PROBE], env=env, capture_output=True,
                          text=True, timeout=120, stdin=subprocess.DEVNULL, check=False)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip().splitlines()[-1]


def test_board_children_never_look_like_a_systemd_unit(tmp_path, monkeypatch):
    """The suite's own unit environment must not leak into a board's children."""
    monkeypatch.setenv("INVOCATION_ID", "0123456789abcdef0123456789abcdef")
    monkeypatch.setenv("JOURNAL_STREAM", "8:424242")
    board = Board(tmp_path, "http://127.0.0.1:9/")
    try:
        env = board.env()
        assert "INVOCATION_ID" not in env and "JOURNAL_STREAM" not in env
        assert env["PATH"] and env["HERMES_HOME"].startswith(str(board.root))
        assert _scope_mode(env) == "in_process"
        # Control: the same probe WITH the marker would wrap the worker in a real user scope.
        assert _scope_mode(dict(env, INVOCATION_ID="0123456789abcdef0123456789abcdef")) != "in_process"
    finally:
        board.close()


def _fake_gateway(home: Path) -> subprocess.Popen:
    """A process that looks like a cold-started gateway for ``home`` and reaps on SIGTERM."""
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)",
         "gateway", "run", "--quiet", "--idle-exit"],
        env=dict(os.environ, HERMES_HOME=str(home)),
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def test_close_kills_only_the_gateways_under_the_boards_own_home(tmp_path):
    """Teardown keys on this board's ``HERMES_HOME``: a live daemon can never be matched or killed."""
    board = Board(tmp_path / "board", "http://127.0.0.1:9/")
    foreign_home = tmp_path / "foreign" / ".hermes"
    foreign_home.mkdir(parents=True)
    own = _fake_gateway(board.hermes_home)
    foreign = _fake_gateway(foreign_home)
    try:
        wait_until(lambda: own.pid in gateway_pids_under(board.root), 20,
                   "the board's own gateway lookalike to be listed")
        wait_until(lambda: foreign.pid in gateway_pids_under(tmp_path / "foreign"), 20,
                   "the foreign gateway lookalike to be listed")
        board.close()
        wait_until(lambda: not pid_alive(own.pid), 20, "Board.close() to kill its own gateway")
        assert pid_alive(foreign.pid), "teardown killed a gateway outside the board's home"
    finally:
        board.close()
        foreign.terminate()
        try:
            foreign.wait(timeout=10)
        except subprocess.TimeoutExpired:
            foreign.kill()


def test_close_tolerates_a_stale_gateway_whose_home_is_gone(tmp_path):
    """A stale gateway from a deleted profile dir must not make teardown raise.

    ``gateway_pids_under`` used to ``resolve()`` every foreign ``HERMES_HOME``. Under
    ``tests/home_io_guard`` a stat into the real home tree is refused outright, so one stale
    ``gateway run`` pointing at a deleted profile made ``Board.close()`` raise — teardown failing
    on the very leak it exists to reap. The comparison is lexical first now, so a gone (or
    guarded) home answers "not mine" from the string.
    """
    board = Board(tmp_path / "board", "http://127.0.0.1:9/")
    # Never created, and under the real home on purpose: resolving it is what the guard refuses.
    gone_home = Path.home() / ".hermes" / "profiles" / "hermes-test-gone-profile" / ".hermes"
    stale = _fake_gateway(gone_home)
    try:
        wait_until(lambda: "gateway run" in " ".join(_proc_argv(stale.pid)), 20,
                   "the stale gateway lookalike to be visible in /proc")
        board.close()  # must not raise
        assert pid_alive(stale.pid), "teardown killed a gateway outside the board's home"
    finally:
        board.close()
        stale.terminate()
        try:
            stale.wait(timeout=10)
        except subprocess.TimeoutExpired:
            stale.kill()


def test_close_is_idempotent(tmp_path):
    """The fixture finalizer closes boards a test already closed in its own ``finally``."""
    board = Board(tmp_path, "http://127.0.0.1:9/")
    board.close()
    board.close()
    assert board._closed is True
