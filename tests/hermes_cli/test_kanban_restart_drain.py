"""Hermetic contracts for the gateway-shutdown kanban drain (``requeued_on_restart``).

A gateway stop/restart must not book in-flight workers as ``crashed``: that charges the retry
budget and records a failure the card never caused (12 of 23 crashes in the 2026-12-29 48h
audit clustered on four gateway restarts). In-flight cards are given a bounded grace window,
then requeued with enough state for the dispatcher to pick them up again, and the crash sweep
on the next startup must not see them as running.

Every test runs against a temp kanban board (HERMES_KANBAN_HOME); the live board and
state.db are never opened.
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_restart_drain as krd

DEAD_PID = 999_999


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / "kanban-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_WORKSPACE",
                "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(var, raising=False)
    kb.init_db()
    krd.end_shutdown_drain()
    yield home
    krd.end_shutdown_drain()


def _seed_running(conn, title="in-flight card", *, lane="ready"):
    """A running card claimed by this host whose worker PID is dead."""
    tid = kb.create_task(conn, title=title, assignee="builder")
    if lane == "review":
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (tid,))
        claimed = kb.claim_review_task(conn, tid)
    else:
        claimed = kb.claim_task(conn, tid)
    assert claimed is not None and claimed.status == "running"
    now = int(time.time())
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET worker_pid = ?, worker_started_at = ?, started_at = ?, "
            "claim_expires = ? WHERE id = ?",
            (DEAD_PID, f"deadbeef|{now}", now - 3600, now + 3600, tid),
        )
    return tid


def _row(conn, tid):
    return conn.execute(
        "SELECT status, claim_lock, claim_expires, worker_pid, worker_started_at, "
        "current_run_id, consecutive_failures, last_failure_error FROM tasks WHERE id = ?",
        (tid,),
    ).fetchone()


def _events(conn, tid):
    return [r["kind"] for r in conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (tid,))]


# --- the defect this fixes -------------------------------------------------------------


def test_crash_sweep_books_an_undrained_dead_worker_as_crashed(board):
    """Control: without the drain, the post-restart sweep books the crash and charges budget."""
    with kbc.connect() as conn:
        tid = _seed_running(conn)
        assert tid in kbd.detect_crashed_workers(conn)
        row = _row(conn, tid)
        assert row["status"] == "ready"
        assert row["current_run_id"] is None
        assert row["consecutive_failures"] == 1
        run = conn.execute(
            "SELECT status, outcome FROM task_runs WHERE task_id = ? ORDER BY id DESC LIMIT 1",
            (tid,),
        ).fetchone()
        assert run["status"] == "crashed" and run["outcome"] == "crashed"


def test_inflight_worker_is_requeued_on_restart_not_crashed(board):
    with kbc.connect() as conn:
        tid = _seed_running(conn)

    requeued = asyncio.run(krd.drain_kanban_workers_for_shutdown(
        grace_seconds=0.05, poll_interval=0.01, board_slugs=["default"]))
    assert requeued == [tid]

    with kbc.connect() as conn:
        row = _row(conn, tid)
        assert row["status"] == "ready"
        assert row["claim_lock"] is None and row["claim_expires"] is None
        assert row["worker_pid"] is None and row["worker_started_at"] is None
        assert row["current_run_id"] is None
        # A planned restart is not a failure: no retry budget charged.
        assert row["consecutive_failures"] == 0
        assert row["last_failure_error"] is None

        run = conn.execute(
            "SELECT status, outcome, metadata FROM task_runs WHERE task_id = ? "
            "ORDER BY id DESC LIMIT 1", (tid,),
        ).fetchone()
        assert run["status"] == krd.SHUTDOWN_REQUEUE_OUTCOME == "requeued_on_restart"
        assert run["outcome"] == "requeued_on_restart"
        meta = json.loads(run["metadata"])
        # Enough state to respawn: identity, attempt count, owner, timestamps.
        assert meta["assignee"] == "builder"
        assert meta["attempt"] == 1
        assert meta["run_id"] is not None
        assert meta["worker_pid"] == DEAD_PID
        assert meta["started_at"] is not None and meta["requeued_at"] >= meta["started_at"]
        assert meta["reason"] == krd.SHUTDOWN_REQUEUE_REASON

        events = _events(conn, tid)
        assert "requeued_on_restart" in events
        assert "crashed" not in events

        # The next startup's crash sweep must not book the requeued card as a crash.
        assert kbd.detect_crashed_workers(conn) == []
        assert _row(conn, tid)["consecutive_failures"] == 0


def test_review_lane_worker_returns_to_review_not_ready(board):
    with kbc.connect() as conn:
        tid = _seed_running(conn, lane="review")

    requeued = asyncio.run(krd.drain_kanban_workers_for_shutdown(
        grace_seconds=0.05, poll_interval=0.01, board_slugs=["default"]))
    assert requeued == [tid]
    with kbc.connect() as conn:
        assert _row(conn, tid)["status"] == "review"
        run = conn.execute(
            "SELECT outcome FROM task_runs WHERE task_id = ? ORDER BY id DESC LIMIT 1", (tid,)
        ).fetchone()
        assert run["outcome"] == "requeued_on_restart"


def test_other_host_cards_are_never_requeued(board):
    with kbc.connect() as conn:
        tid = _seed_running(conn)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET claim_lock = 'otherhost:42' WHERE id = ?", (tid,))

    requeued = asyncio.run(krd.drain_kanban_workers_for_shutdown(
        grace_seconds=0.0, board_slugs=["default"]))
    assert requeued == []
    with kbc.connect() as conn:
        assert _row(conn, tid)["status"] == "running"


# --- grace window ---------------------------------------------------------------------


def test_grace_window_is_respected_and_bounded(board):
    with kbc.connect() as conn:
        a = _seed_running(conn, "card a")
        b = _seed_running(conn, "card b")

    started = time.monotonic()
    requeued = asyncio.run(krd.drain_kanban_workers_for_shutdown(
        grace_seconds=0.25, poll_interval=0.02, board_slugs=["default"]))
    elapsed = time.monotonic() - started
    assert sorted(requeued) == sorted([a, b])
    assert elapsed >= 0.2, "the drain must actually wait inside the grace window"
    assert elapsed < 3.0, "the drain must stay bounded by the grace window"


def test_worker_finishing_inside_grace_window_is_not_requeued(board, monkeypatch):
    with kbc.connect() as conn:
        tid = _seed_running(conn, "finishes inside grace")
        run_id = _row(conn, tid)["current_run_id"]

    async def scenario():
        loop = asyncio.get_running_loop()
        saw_inflight = asyncio.Event()
        original_count = krd._count_pending

        def counting(slugs):
            pending = original_count(slugs)
            if pending:
                loop.call_soon_threadsafe(saw_inflight.set)
            return pending

        monkeypatch.setattr(krd, "_count_pending", counting)

        async def finish():
            # Wait until the drain has actually observed the card in flight, so the
            # completion lands inside the grace window rather than before the first poll.
            await saw_inflight.wait()
            with kbc.connect() as c:
                assert kb.complete_task(
                    c, tid, result="finished inside grace", expected_run_id=run_id)

        fin = asyncio.create_task(finish())
        requeued = await krd.drain_kanban_workers_for_shutdown(
            grace_seconds=3.0, poll_interval=0.02, board_slugs=["default"])
        await fin
        return requeued

    requeued = asyncio.run(scenario())
    assert requeued == []
    with kbc.connect() as conn:
        row = _row(conn, tid)
        assert row["status"] == "done"
        events = _events(conn, tid)
        assert "completed" in events
        assert "requeued_on_restart" not in events


# --- idempotence / admission gate -------------------------------------------------------


def test_double_stop_requeue_is_idempotent(board):
    with kbc.connect() as conn:
        tid = _seed_running(conn)

    first = asyncio.run(krd.drain_kanban_workers_for_shutdown(
        grace_seconds=0.0, board_slugs=["default"]))
    second = asyncio.run(krd.drain_kanban_workers_for_shutdown(
        grace_seconds=0.0, board_slugs=["default"]))
    assert first == [tid] and second == []

    with kbc.connect() as conn:
        assert _events(conn, tid).count("requeued_on_restart") == 1
        n_runs = conn.execute(
            "SELECT COUNT(*) FROM task_runs WHERE task_id = ?", (tid,)).fetchone()[0]
        assert n_runs == 1
        assert _row(conn, tid)["status"] == "ready"


def test_shutdown_drain_admission_gate_is_idempotent_and_closes_spawns(
        board, all_assignees_spawnable):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ready card", assignee="builder")

        krd.begin_shutdown_drain()
        krd.begin_shutdown_drain()
        assert krd.shutdown_drain_active() is True

        calls = []
        gated = kbd.dispatch_once(
            conn, spawn_fn=lambda *a, **k: calls.append(a) or 424242)
        assert gated.spawning_paused == "gateway_shutdown_drain"
        assert gated.spawned == [] and calls == []
        assert _row(conn, tid)["status"] == "ready"

        krd.end_shutdown_drain()
        assert krd.shutdown_drain_active() is False
        unlocked = kbd.dispatch_once(
            conn, spawn_fn=lambda *a, **k: calls.append(a) or 424242)
        assert gated.spawning_paused != unlocked.spawning_paused
        assert [row[0] for row in unlocked.spawned] == [tid]


# --- config + budget -------------------------------------------------------------------


def test_grace_seconds_default_and_clamp():
    assert krd.DEFAULT_SHUTDOWN_DRAIN_GRACE_SECONDS == 30.0
    assert krd.shutdown_drain_grace_seconds({}) == 30.0
    assert krd.shutdown_drain_grace_seconds({"shutdown_drain_grace_seconds": 12}) == 12.0
    assert krd.shutdown_drain_grace_seconds({"shutdown_drain_grace_seconds": "nope"}) == 30.0
    assert krd.shutdown_drain_grace_seconds({"shutdown_drain_grace_seconds": -5}) == 0.0
    assert krd.shutdown_drain_grace_seconds({"shutdown_drain_grace_seconds": 10**9}) == 3600.0


def test_drain_budget_never_outruns_the_watchdog_leash():
    # grace fits under the leash minus cleanup reserve
    assert krd.resolve_kanban_drain_budget(30, watchdog_delay=70, elapsed=10) == 30.0
    # remaining leash minus reserve clamps the grace window
    assert krd.resolve_kanban_drain_budget(30, watchdog_delay=40, elapsed=5) == 25.0
    # an exhausted leash cannot extend the stop
    assert krd.resolve_kanban_drain_budget(30, watchdog_delay=0) == 0.0
    assert krd.resolve_kanban_drain_budget(30, watchdog_delay=30, elapsed=30) == 0.0
    # 0 disables the grace window: requeue at once, never wait
    assert krd.resolve_kanban_drain_budget(0, watchdog_delay=70) == 0.0
    assert krd.resolve_kanban_drain_budget(0, watchdog_delay=40, elapsed=5) == 0.0
    # the wait never pushes past the leash; when it waits, the cleanup reserve fits too
    for leash in (30.0, 40.0, 60.0, 120.0):
        for elapsed in (0.0, 10.0, leash / 2, leash):
            budget = krd.resolve_kanban_drain_budget(
                30, watchdog_delay=leash, elapsed=elapsed, cleanup_reserve_s=10.0)
            assert elapsed + budget <= leash + 1e-9
            if budget > 0.0:
                assert elapsed + budget + 10.0 <= leash + 1e-9


# --- gateway stop-path wiring ----------------------------------------------------------


class _BareRunner:
    """A shutdown-path double without launchd / restart attributes (getattr-guarded)."""


def test_restart_drain_timeout_never_floors_the_kanban_wait(board):
    """The kanban phase is a NEW wait after the turn drain: no drain-timeout floor."""
    from gateway import kanban_shutdown_drain as ksd

    # restart_drain_timeout=60 -> watchdog leash = 60 + 60 = 120s. The turn drain may
    # already have spent all 60s: the kanban wait is clamped to the leash left
    # (120 - 60 - 10 reserve = 50s) and the 30s grace -> 30s, total 90s < 120s.
    assert ksd.kanban_stop_budget(_BareRunner(), timeout=60.0, elapsed=60.0) == 30.0
    # restart_drain_timeout=120 -> leash = 180s. Spending all 120s still leaves
    # 180 - 120 - 10 = 50s for the grace window (30s), total 150s < 180s; the old floor
    # waited 120s more and pushed the stop to 240s past the 180s hard exit.
    assert ksd.kanban_stop_budget(_BareRunner(), timeout=120.0, elapsed=120.0) == 30.0
    # the grace window is still clamped when the leash runs out mid-stop
    assert ksd.kanban_stop_budget(_BareRunner(), timeout=120.0, elapsed=160.0) == 10.0
    assert ksd.kanban_stop_budget(_BareRunner(), timeout=120.0, elapsed=175.0) == 0.0


def test_zero_grace_requeues_immediately_even_with_a_restart_drain_timeout(board, monkeypatch):
    from gateway import kanban_shutdown_drain as ksd

    monkeypatch.setattr(krd, "shutdown_drain_grace_seconds", lambda: 0.0)
    # 0 means requeue at once: a configured restart_drain_timeout is not a floor.
    assert ksd.kanban_stop_budget(_BareRunner(), timeout=60.0, elapsed=0.0) == 0.0


def test_gateway_stop_entry_point_gets_the_grace_window_under_the_default_leash(board):
    from gateway import kanban_shutdown_drain as ksd

    # Default restart_drain_timeout is 0; the grace window is still the configured 30s
    # (default leash 60s minus the 10s cleanup reserve = 50s ceiling).
    budget = ksd.kanban_stop_budget(_BareRunner(), timeout=0.0, elapsed=0.0)
    assert budget == krd.shutdown_drain_grace_seconds() == 30.0
    # An elapsed stop whose leash has no room left cannot extend shutdown at all.
    assert ksd.kanban_stop_budget(_BareRunner(), timeout=0.0, elapsed=50.0) == 0.0


def test_gateway_stop_entry_point_never_raises_into_teardown(board, monkeypatch):
    from gateway import kanban_shutdown_drain as ksd

    async def boom(**_kwargs):
        raise RuntimeError("kanban layer exploded")

    monkeypatch.setattr(krd, "drain_kanban_workers_for_shutdown", boom)
    assert asyncio.run(ksd.drain_kanban_on_shutdown(_BareRunner(), timeout=0.0, elapsed=0.0)) == []
