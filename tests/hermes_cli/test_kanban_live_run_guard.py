"""Invariant: a status transition never orphans a run that is still executing its card.

Defect 3 of t_8781e723. ``hermes kanban schedule`` used to accept a card that had a
live run: it nulled the claim and closed the run row while the worker kept
heartbeating, so the worker's own completion had no valid target state. The same
shape applies to ``block``, ``unblock`` (re-queue) and ``promote`` (a second worker
beside the first).

The fence keys on three facts together — a ``worker_pid`` that is alive and still the
process we spawned, and a heartbeat inside the dispatcher's max-stale window — so a
crashed card (dead PID / stale heartbeat) re-schedules normally. Only the run's own
worker (``expected_run_id``) hands off silently; ``force=True`` overrides and records
a ``live_run_forced`` event. ``inconsistent_live_runs`` reports rows that already
disagree, and ``clear_stranded_run`` clears one with an audit event (never silently).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban as kcli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _dead_pid() -> int:
    """A pid that has existed and exited: the worker is gone, its number may be reused."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return int(proc.pid)


def _live_card(conn, *, pid: int | None = None, heartbeat: str = "fresh") -> tuple[str, int]:
    """A ``running`` card with a spawned worker; this process stands in for the worker."""
    tid = kb.create_task(conn, title="live", assignee="coder")
    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, int(os.getpid() if pid is None else pid), run_id=run_id)
    if heartbeat == "fresh":
        assert kbd.heartbeat_worker(conn, tid, expected_run_id=run_id) is True
    elif heartbeat == "stale":
        old = int(time.time()) - kb.DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS - 60
        conn.execute("UPDATE tasks SET last_heartbeat_at = ? WHERE id = ?", (old, tid))
        conn.execute("UPDATE task_runs SET last_heartbeat_at = ? WHERE id = ?", (old, run_id))
        conn.commit()
    return tid, int(run_id)


def _events(conn, tid: str, kind: str) -> list:
    return [e for e in kb.list_events(conn, tid) if e.kind == kind]


def _stranded_card(conn) -> tuple[str, int]:
    """The residue of an orphaned transition: a closed run whose worker still runs."""
    tid, run_id = _live_card(conn)
    ended = int(time.time()) - kb.RECLAIM_DEFER_GRACE_SECONDS - 10
    conn.execute(
        "UPDATE task_runs SET status = 'scheduled', outcome = 'scheduled', ended_at = ? WHERE id = ?",
        (ended, run_id),
    )
    conn.execute(
        "UPDATE tasks SET status = 'scheduled', current_run_id = NULL, claim_lock = NULL, "
        "claim_expires = NULL, worker_pid = NULL WHERE id = ?", (tid,),
    )
    conn.commit()
    return tid, int(run_id)


# --- (a) schedule refused while a live run exists ---------------------------

def test_schedule_refuses_a_live_run(conn):
    tid, run_id = _live_card(conn)

    with pytest.raises(kb.LiveRunStrandedError) as excinfo:
        kb.schedule_task(conn, tid, reason="waiting on a window")

    message = str(excinfo.value)
    assert tid in message and f"run {run_id}" in message and f"pid {os.getpid()}" in message
    assert "--force" in message and "hermes kanban reclaim" in message

    # Nothing moved: the worker still owns an open run it can hand off from.
    assert kb.get_task(conn, tid).status == "running"
    assert kb._current_run_id(conn, tid) == run_id
    assert conn.execute("SELECT ended_at FROM task_runs WHERE id = ?", (run_id,)).fetchone()["ended_at"] is None
    assert _events(conn, tid, "scheduled") == []


def test_cli_schedule_refusal_is_the_operator_message(conn, capsys):
    tid, run_id = _live_card(conn)

    rc = kcli._cmd_schedule(argparse.Namespace(task_id=tid, ids=None, reason=[], force=False))

    assert rc == 1
    err = capsys.readouterr().err
    assert tid in err and f"run {run_id}" in err and "refusing to schedule" in err
    assert kb.get_task(conn, tid).status == "running"


def test_schedule_lets_the_run_owner_park_its_own_card(conn):
    """A worker parking its own card is the normal handoff — never a false refusal."""
    tid, run_id = _live_card(conn)

    assert kb.schedule_task(conn, tid, reason="own handoff", expected_run_id=run_id) is True
    assert kb.get_task(conn, tid).status == "scheduled"
    # The owner's own transition is not an override, so it is not audited as one.
    assert _events(conn, tid, "live_run_forced") == []


# --- (b) a crashed card still re-schedules --------------------------------

def test_schedule_allowed_once_the_pid_is_dead(conn):
    tid, run_id = _live_card(conn, pid=_dead_pid())

    assert kb.schedule_task(conn, tid, reason="crashed") is True
    assert kb.get_task(conn, tid).status == "scheduled"
    assert conn.execute("SELECT ended_at FROM task_runs WHERE id = ?", (run_id,)).fetchone()["ended_at"] is not None


def test_schedule_allowed_once_the_heartbeat_is_stale(conn):
    """A live PID with no heartbeat inside the max-stale window is wedged, not live."""
    tid, _ = _live_card(conn, heartbeat="stale")

    assert kb.schedule_task(conn, tid, reason="wedged") is True
    assert kb.get_task(conn, tid).status == "scheduled"


# --- (c) force override transitions and records the event -----------------

def test_force_schedule_overrides_and_records_the_event(conn):
    tid, run_id = _live_card(conn)

    assert kb.schedule_task(conn, tid, reason="operator override", force=True) is True
    assert kb.get_task(conn, tid).status == "scheduled"

    events = _events(conn, tid, "live_run_forced")
    assert len(events) == 1
    payload = events[0].payload
    assert payload["action"] == "schedule"
    assert payload["state"] == "live"
    assert payload["run_id"] == run_id
    assert payload["worker_pid"] == os.getpid()


# --- (d) block / re-queue are guarded the same way ------------------------

def test_block_refuses_a_live_run_and_force_overrides(conn):
    tid, run_id = _live_card(conn)

    with pytest.raises(kb.LiveRunStrandedError):
        kb.block_task(conn, tid, reason="someone else parks it", kind="needs_input")
    assert kb.get_task(conn, tid).status == "running"

    assert kb.block_task(conn, tid, reason="operator override", kind="needs_input", force=True) is True
    assert kb.get_task(conn, tid).status == "blocked"
    events = _events(conn, tid, "live_run_forced")
    assert events and events[0].payload["action"] == "block"
    assert events[0].payload["run_id"] == run_id


def test_unblock_refuses_a_stranded_worker_and_force_overrides(conn):
    """Re-queueing a card whose old worker still runs would put a second worker on it."""
    tid, run_id = _stranded_card(conn)

    with pytest.raises(kb.LiveRunStrandedError) as excinfo:
        kb.unblock_task(conn, tid)
    assert "was closed but worker pid" in str(excinfo.value)
    assert kb.get_task(conn, tid).status == "scheduled"

    assert kb.unblock_task(conn, tid, force=True) is True
    assert kb.get_task(conn, tid).status == "ready"
    events = _events(conn, tid, "live_run_forced")
    assert events and events[0].payload["action"] == "unblock"
    assert events[0].payload["state"] == "stranded"
    assert events[0].payload["run_id"] == run_id


def test_promote_refuses_a_stranded_worker(conn):
    """Promotion cannot orphan a run, but it would spawn a second worker beside it."""
    tid, _ = _stranded_card(conn)
    conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (tid,))
    conn.commit()

    ok, reason = kb.promote_task(conn, tid, actor="operator")
    assert ok is False and "refusing to promote" in (reason or "")
    # `promote` has no override flag: a message naming `--force` would be untruthful.
    assert "--force" not in reason
    assert f"`hermes kanban reclaim {tid}`" in reason
    assert kb.get_task(conn, tid).status == "todo"


# --- (e) inconsistency report --------------------------------------------

def test_inconsistency_report_lists_and_clears_disagreeing_cards(conn):
    healthy_tid, _ = _live_card(conn)
    stranded_tid, stranded_run = _stranded_card(conn)
    clean_tid = kb.create_task(conn, title="clean", assignee="coder")
    kb.schedule_task(conn, clean_tid, reason="normal park")

    rows = kb.inconsistent_live_runs(conn)

    reported = {row["task_id"] for row in rows}
    assert stranded_tid in reported
    assert healthy_tid not in reported   # its open run matches its running status
    assert clean_tid not in reported     # no run, nothing executing it
    row = next(r for r in rows if r["task_id"] == stranded_tid)
    assert row["run_id"] == stranded_run
    assert row["worker_pid"] == os.getpid()
    assert row["open_run"] is False and row["status"] == "scheduled"

    assert kb.clear_stranded_run(conn, stranded_tid, stranded_run, reason="verified stale worker") is True
    events = _events(conn, stranded_tid, "stranded_run_cleared")
    assert len(events) == 1
    assert events[0].payload["run_id"] == stranded_run
    assert events[0].payload["reason"] == "verified stale worker"

    # Reporting is read-only for the run row; clearing records the acknowledgement.
    remaining = {r["task_id"] for r in kb.inconsistent_live_runs(conn)}
    assert stranded_tid not in remaining


def test_clear_reclaims_an_open_leaked_run(conn):
    """An open run row that disagrees with a non-running card is closed, not left dangling."""
    tid, run_id = _live_card(conn)
    conn.execute(
        "UPDATE tasks SET status = 'blocked', claim_lock = NULL, claim_expires = NULL WHERE id = ?",
        (tid,),
    )
    conn.commit()

    assert {r["task_id"] for r in kb.inconsistent_live_runs(conn)} == {tid}
    assert kb.clear_stranded_run(conn, tid, run_id, reason="leaked open run") is True
    assert kb._current_run_id(conn, tid) is None
    closed = conn.execute(
        "SELECT status, outcome, ended_at FROM task_runs WHERE id = ?", (run_id,)
    ).fetchone()
    assert closed["status"] == "reclaimed" and closed["outcome"] == "reclaimed"
    assert closed["ended_at"] is not None
    assert kb.inconsistent_live_runs(conn) == []


def test_cli_inconsistencies_reports_then_clears_with_an_event(conn, capsys):
    """The operator surface: `hermes kanban inconsistencies [--clear]`."""
    stranded_tid, stranded_run = _stranded_card(conn)
    healthy_tid, _ = _live_card(conn)

    rc = kcli._cmd_inconsistencies(argparse.Namespace(json=True, clear=False, reason=None))
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert {row["task_id"] for row in rows} == {stranded_tid}
    assert rows[0]["run_id"] == stranded_run

    rc = kcli._cmd_inconsistencies(
        argparse.Namespace(json=True, clear=True, reason="verified stale worker"),
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert {row["task_id"] for row in payload["cleared"]} == {stranded_tid}
    assert healthy_tid not in {row["task_id"] for row in payload["inconsistent"]}
    assert kb.inconsistent_live_runs(conn) == []
    events = _events(conn, stranded_tid, "stranded_run_cleared")
    assert events and events[0].payload["reason"] == "verified stale worker"


def test_cli_inconsistencies_human_output_says_nothing_was_rewritten(conn, capsys):
    stranded_tid, _ = _stranded_card(conn)

    rc = kcli._cmd_inconsistencies(argparse.Namespace(json=False, clear=False, reason=None))

    assert rc == 0
    out = capsys.readouterr().out
    assert stranded_tid in out and "Nothing was rewritten" in out
    assert kb.get_task(conn, stranded_tid).status == "scheduled"
