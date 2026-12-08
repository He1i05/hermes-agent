"""The zombie reaper waits only on children the dispatcher itself spawned.

POSIX ``waitpid(-1)`` collects ANY child of the gateway process: ACP provider processes and
background terminal children were booked as "zombie worker(s)" (and their own handlers lost the
wait status they needed). ``_default_spawn`` records the workers it starts, and
``reap_worker_zombies`` must wait on exactly those.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_worker_reaper as reaper
from tests.waiting import wait_until


def _exiting_child(code: int = 0) -> subprocess.Popen:
    """A real child that exits at once, left uncollected by this process."""
    return subprocess.Popen(
        [sys.executable, "-c", f"raise SystemExit({code})"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _is_zombie(pid: int) -> bool:
    """True once *pid* exited and is waiting to be collected — read, never reaped."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except FileNotFoundError:
        return True
    return stat.rsplit(")", 1)[1].split()[0] == "Z"


@pytest.mark.platforms("linux")
def test_reaper_ignores_children_it_did_not_spawn(monkeypatch):
    """A registered worker is collected; a foreign child of the same process is left for its own
    handler (and can still be waited on), never booked as a zombie worker."""
    monkeypatch.setattr(reaper, "spawned_worker_pids", {})
    monkeypatch.setattr(kbd, "_recent_worker_exits", {})
    ours, foreign = _exiting_child(), _exiting_child()
    reaper.spawned_worker_pids[ours.pid] = None
    try:
        wait_until(lambda: _is_zombie(ours.pid) and _is_zombie(foreign.pid),
                   what="both children exited")
        assert kbd.reap_worker_zombies() == [ours.pid]
        assert kbd._classify_worker_exit(ours.pid) == ("clean_exit", 0)
        # The foreign child was never ours to reap: its own handler can still collect it.
        assert os.waitpid(foreign.pid, os.WNOHANG) == (foreign.pid, 0)
        assert reaper.spawned_worker_pids == {}, "a reaped worker leaves the registry"
    finally:
        ours.returncode, foreign.returncode = 0, 0


@pytest.mark.platforms("linux")
def test_reaped_worker_exit_code_is_classified(monkeypatch):
    """The rate-limit sentinel exit is still decoded from a worker the reaper collected."""
    monkeypatch.setattr(reaper, "spawned_worker_pids", {})
    monkeypatch.setattr(kbd, "_recent_worker_exits", {})
    worker = _exiting_child(kb.KANBAN_RATE_LIMIT_EXIT_CODE)
    reaper.spawned_worker_pids[worker.pid] = None
    try:
        wait_until(lambda: _is_zombie(worker.pid), what="worker exited")
        assert kbd.reap_worker_zombies() == [worker.pid]
        assert kbd._classify_worker_exit(worker.pid) == ("rate_limited", kb.KANBAN_RATE_LIMIT_EXIT_CODE)
    finally:
        worker.returncode = 0


@pytest.mark.platforms("posix")
def test_reaper_never_waits_on_a_foreign_child(monkeypatch):
    """The wait calls name the registered pids only: ``waitpid(-1)`` is never used."""
    monkeypatch.setattr(reaper, "spawned_worker_pids", {4242: None})
    waited = []

    def fake_waitpid(pid, options):
        waited.append((pid, options))
        return (0, 0)

    monkeypatch.setattr(reaper.os, "waitpid", fake_waitpid)

    assert kbd.reap_worker_zombies() == []
    assert waited == [(4242, os.WNOHANG)], "only our own spawned workers may be waited on"
