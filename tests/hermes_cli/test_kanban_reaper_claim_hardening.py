"""Damaged-claim reclaim hardening in ``kanban_db.release_stale_claims``.

Failing cases reproduce the 2026-12-06 frozen claim: two ``stale running`` fixture
rows carried ``claim_expires`` in 2027, ``worker_pid`` NULL while ``claim_lock`` was
set, and a ``current_run_id`` pointing at another card's run. Every existing sweep
skipped them (the crash sweep needs a pid, the orphan sweep needs a NULL expiry, the
TTL sweep waits for the stamp), so they held both ``@builder`` slots for 2.5 h.

Positive controls keep the legitimate paths intact: a fresh claim inside the spawn
grace is not reaped, a normal TTL reclaim still works, and a live worker's claim is
still extended instead of reclaimed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / "scratch-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _claimed(conn, title: str = "card", assignee: str = "builder"):
    task = kb.create_task(conn, title=title, assignee=assignee)
    claimed = kb.claim_task(conn, task)
    assert claimed is not None and claimed.status == "running"
    return task


def _run_id(conn, task: str) -> int:
    return int(conn.execute("SELECT current_run_id FROM tasks WHERE id = ?", (task,)).fetchone()[0])


def _reclaimed_events(conn, task: str) -> list[dict]:
    rows = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'reclaimed' ORDER BY id",
        (task,),
    ).fetchall()
    return [json.loads(row["payload"]) for row in rows if row["payload"]]


# ---------------------------------------------------------------------------
# Failing cases: the three frozen-claim shapes
# ---------------------------------------------------------------------------


def test_implausible_far_future_claim_expires_is_reclaimed(kanban_home):
    """A stamp beyond ``now + horizon`` cannot come from a live claim; waiting is forever."""
    with kbc.connect() as conn:
        task = _claimed(conn, "stale running")
        far_future = int(time.time()) + 40 * 24 * 3600  # incident rows: 2027-01-15
        conn.execute("UPDATE tasks SET claim_expires = ? WHERE id = ?", (far_future, task))

        assert kb.release_stale_claims(conn, signal_fn=lambda _p, _s: None) == 1

        row = conn.execute(
            "SELECT status, claim_lock, claim_expires, worker_pid FROM tasks WHERE id = ?", (task,),
        ).fetchone()
        assert row["status"] == "ready"
        assert row["claim_lock"] is None and row["claim_expires"] is None and row["worker_pid"] is None
        payload = _reclaimed_events(conn, task)[0]
        assert payload["reason"] == "implausible_expiry"
        assert payload["claim_expires"] == far_future


def test_unbound_claim_is_reclaimed_after_the_spawn_grace(kanban_home):
    """``claim_lock`` set with ``worker_pid`` NULL: the dispatcher died mid-spawn."""
    with kbc.connect() as conn:
        task = _claimed(conn, "unbound claim")
        # Age the claim's own run past the grace window (the claim itself is otherwise fresh).
        conn.execute(
            "UPDATE task_runs SET started_at = ? WHERE task_id = ?",
            (int(time.time()) - 3600, task),
        )

        assert kb.release_stale_claims(conn, signal_fn=lambda _p, _s: None) == 1

        row = conn.execute("SELECT status FROM tasks WHERE id = ?", (task,)).fetchone()
        assert row["status"] == "ready"
        assert _reclaimed_events(conn, task)[0]["reason"] == "unbound_claim"


def test_foreign_current_run_id_is_reclaimed_without_touching_the_foreign_run(kanban_home):
    """``task_runs.task_id != tasks.id``: nothing else enforces that invariant."""
    with kbc.connect() as conn:
        victim = _claimed(conn, "crossed pointer")
        other = _claimed(conn, "owns the run")
        victim_run = _run_id(conn, victim)
        other_run = _run_id(conn, other)
        # The incident shape: the victim's own run is gone/closed and its pointer
        # now names another task's live run.
        conn.execute(
            "UPDATE task_runs SET status = 'reclaimed', outcome = 'reclaimed', ended_at = ? "
            "WHERE id = ?",
            (int(time.time()), victim_run),
        )
        conn.execute("UPDATE tasks SET current_run_id = ? WHERE id = ?", (other_run, victim))

        assert kb.release_stale_claims(conn, signal_fn=lambda _p, _s: None) == 1

        victim_row = conn.execute(
            "SELECT status, current_run_id FROM tasks WHERE id = ?", (victim,),
        ).fetchone()
        assert victim_row["status"] == "ready"
        assert victim_row["current_run_id"] is None
        # The foreign run is untouched: no outcome written into another task's history.
        foreign = conn.execute(
            "SELECT task_id, status, ended_at FROM task_runs WHERE id = ?", (other_run,),
        ).fetchone()
        assert foreign["task_id"] == other
        assert foreign["ended_at"] is None
        other_row = conn.execute("SELECT status FROM tasks WHERE id = ?", (other,)).fetchone()
        assert other_row["status"] == "running"
        payload = _reclaimed_events(conn, victim)[0]
        assert payload["reason"] == "run_mismatch"
        assert payload["foreign_run_id"] == other_run


def test_end_run_never_closes_a_foreign_run(kanban_home):
    """Defence in depth: ``_end_run`` is task-scoped even when called directly."""
    with kbc.connect() as conn:
        victim = _claimed(conn, "victim")
        other = _claimed(conn, "other")
        other_run = _run_id(conn, other)
        conn.execute("UPDATE tasks SET current_run_id = ? WHERE id = ?", (other_run, victim))
        with kbc.write_txn(conn):
            kb._end_run(conn, victim, outcome="completed", summary="must not land elsewhere")

    with kbc.connect() as conn:
        foreign = conn.execute(
            "SELECT status, outcome, summary, ended_at FROM task_runs WHERE id = ?", (other_run,),
        ).fetchone()
        assert foreign["status"] == "running"
        assert foreign["outcome"] is None and foreign["summary"] is None
        assert foreign["ended_at"] is None


def test_extend_run_claim_skips_a_foreign_run(kanban_home):
    with kbc.connect() as conn:
        victim = _claimed(conn, "victim")
        other = _claimed(conn, "other")
        other_run = _run_id(conn, other)
        conn.execute("UPDATE tasks SET current_run_id = ? WHERE id = ?", (other_run, victim))
        before = conn.execute(
            "SELECT claim_expires FROM task_runs WHERE id = ?", (other_run,),
        ).fetchone()[0]

        with kbc.write_txn(conn):
            assert kb._extend_run_claim(conn, victim, int(time.time()) + 999) is None

        after = conn.execute(
            "SELECT claim_expires FROM task_runs WHERE id = ?", (other_run,),
        ).fetchone()[0]
        assert after == before


# ---------------------------------------------------------------------------
# Positive controls: legitimate claims are left alone
# ---------------------------------------------------------------------------


def test_fresh_unbound_claim_inside_the_grace_is_not_reclaimed(kanban_home):
    """claim_task -> spawn binding leaves ``worker_pid`` NULL for seconds: hands off."""
    with kbc.connect() as conn:
        task = _claimed(conn, "just claimed")

        assert kb.release_stale_claims(conn, signal_fn=lambda _p, _s: None) == 0

        row = conn.execute(
            "SELECT status, claim_lock, consecutive_failures FROM tasks WHERE id = ?", (task,),
        ).fetchone()
        assert row["status"] == "running"
        assert row["claim_lock"] is not None
        assert row["consecutive_failures"] == 0


def test_ordinary_ttl_expiry_still_reclaims(kanban_home):
    with kbc.connect() as conn:
        task = _claimed(conn, "expired")
        conn.execute(
            "UPDATE tasks SET claim_expires = ? WHERE id = ?", (int(time.time()) - 60, task),
        )

        assert kb.release_stale_claims(conn, signal_fn=lambda _p, _s: None) == 1
        assert conn.execute("SELECT status FROM tasks WHERE id = ?", (task,)).fetchone()[0] == "ready"
        assert _reclaimed_events(conn, task)[0]["reason"] == "ttl_expired"


def test_live_worker_claim_is_extended_not_reclaimed(kanban_home, monkeypatch):
    """The extend path survives the CAS change (it now pins the observed expiry)."""
    with kbc.connect() as conn:
        task = _claimed(conn, "live worker")
        kbd._set_worker_pid(conn, task, 12345)
        conn.execute(
            "UPDATE tasks SET claim_expires = ? WHERE id = ?", (int(time.time()) - 3600, task),
        )
        monkeypatch.setattr(kb, "_pid_alive", lambda _pid: True)

        assert kb.release_stale_claims(conn, signal_fn=lambda _p, _s: None) == 0

        row = conn.execute(
            "SELECT status, claim_expires, consecutive_failures FROM tasks WHERE id = ?", (task,),
        ).fetchone()
        assert row["status"] == "running"
        assert row["claim_expires"] > int(time.time())
        assert row["consecutive_failures"] == 0
        kinds = [event.kind for event in kb.list_events(conn, task)]
        assert "claim_extended" in kinds


def test_live_worker_with_implausible_expiry_gets_it_normalised(kanban_home, monkeypatch):
    """A live pid is not a reason to keep a 2027 stamp: extend rewrites it to now+ttl."""
    with kbc.connect() as conn:
        task = _claimed(conn, "live but stamped 2027")
        kbd._set_worker_pid(conn, task, 12345)
        far_future = int(time.time()) + 40 * 24 * 3600
        conn.execute("UPDATE tasks SET claim_expires = ? WHERE id = ?", (far_future, task))
        monkeypatch.setattr(kb, "_pid_alive", lambda _pid: True)

        assert kb.release_stale_claims(conn, signal_fn=lambda _p, _s: None) == 0

        row = conn.execute("SELECT claim_expires FROM tasks WHERE id = ?", (task,)).fetchone()
        assert row["claim_expires"] < far_future
        assert row["claim_expires"] < int(time.time()) + 3600
