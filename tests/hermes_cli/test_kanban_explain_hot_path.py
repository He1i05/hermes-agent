"""Regression tests for the board-explain hot path (t_ac9a7f66).

``board_explain`` runs on every ``GET /board``. Two properties keep it linear:

1. the inverted ``dependents`` map is built ONCE per read, not once per card
   (it was 1,646 full graph inversions per read on the live board), and
2. the finished payload is memoized for the graph's current event window, so a
   tab re-reading inside that window does not re-load or re-classify anything.

Both are pinned here against the behaviour they replace, not against timings:
the per-call build and the memoized payload must be byte-identical to what a
fresh, unfolded computation produces.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_graph as kbg
from hermes_cli import kanban_explain as ke
from hermes_cli import kanban_failure_class as fc


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_KANBAN_INFRA_RETRY_LIMIT", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_INFRA_COOLDOWN_SECONDS", raising=False)
    kb.init_db()
    with kbc.connect_closing() as conn:
        ke._reset_explain_memo()
        ke._reset_dependents_memo()
        yield conn
        ke._reset_explain_memo()
        ke._reset_dependents_memo()


def _fan_in_board(conn, *, children=3, leaves=20):
    root = kb.create_task(conn, title="root quest", triage=True)
    kids = kbg.decompose_triage_task(
        conn, root, root_assignee="builder",
        children=[{"title": f"child {i}", "assignee": "builder"} for i in range(children)],
    )
    for i in range(leaves):
        kb.create_task(conn, title=f"leaf {i}")
    return root, kids


def test_dependents_index_is_inverted_once_per_board_read(board, monkeypatch):
    """The upward walk must not re-invert the graph per card (O(NxE) -> O(N+E)).

    Before the fix ``nearest_fan_in_root_from`` rebuilt the whole inverse map on
    every call — one full inversion per card, per board read.
    """
    conn = board
    _fan_in_board(conn)
    tasks = kb.list_tasks(conn)

    calls: list[int] = []
    real = fc.build_dependents_index

    def spy(children):
        calls.append(len(children))
        return real(children)

    monkeypatch.setattr(fc, "build_dependents_index", spy)
    out = ke.board_explain(conn, tasks, kanban_cfg={})

    assert len(out) == len(tasks)
    assert len(tasks) > 20
    assert calls == [len(tasks)], f"index built {len(calls)}x for {len(tasks)} cards"


def test_prebuilt_dependents_index_matches_the_per_call_build(board):
    """One threaded index == the historical per-call inversion. No semantic drift."""
    conn = board
    _fan_in_board(conn)
    tasks = kb.list_tasks(conn)
    ids = [t.id for t in tasks]
    now = int(time.time())

    threaded = ke.board_explain(conn, tasks, kanban_cfg={}, now=now)

    # The historical path: no index threaded through, so the walk inverts the
    # children map itself on every card.
    task_map = ke._load_tasks(conn, ids)
    runs = ke._load_runs(conn, ids)
    children = ke._load_children(conn, ids)
    unfolded = {
        tid: ke._explain_for(
            tid, tasks=task_map, runs=runs, children=children,
            kanban_cfg={}, now=now,
        )
        for tid in ids
    }

    assert json.dumps(threaded, sort_keys=True) == json.dumps(unfolded, sort_keys=True)


def test_fan_in_root_is_still_resolved_through_the_index(board):
    """The walk's ANSWER is unchanged: a leaf still reports its nearest root."""
    conn = board
    root, kids = _fan_in_board(conn, children=2, leaves=1)
    tasks = kb.list_tasks(conn)
    explain = ke.board_explain(conn, tasks, kanban_cfg={})
    # Fan-in edges are stored child -> root, so a child's abandon scope is its
    # root's scope, and the root is its own scope.
    assert explain[root]["abandon"]["root"] == root
    assert explain[kids[0]]["abandon"]["root"] == root
    assert explain[kids[0]]["abandon"]["scope"] == explain[root]["abandon"]["scope"]


def test_board_explain_reuse_within_an_event_window(board, monkeypatch):
    """A second read inside the same window re-uses the payload (no re-load)."""
    conn = board
    _fan_in_board(conn, children=2, leaves=10)
    tasks = kb.list_tasks(conn)

    loads = {"runs": 0}
    real_runs = ke._load_runs

    def counting_runs(c, ids):
        loads["runs"] += 1
        return real_runs(c, ids)

    monkeypatch.setattr(ke, "_load_runs", counting_runs)

    first = ke.board_explain(conn, tasks, kanban_cfg={}, now=1796496202)
    second = ke.board_explain(conn, tasks, kanban_cfg={}, now=1796496202)

    assert loads["runs"] == 1, "the memo missed inside one event window"
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_memo_recomputes_the_two_time_dependent_fields(board, monkeypatch):
    """A hit still answers for the READ's clock, not the fill's clock."""
    conn = board
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "600")
    tid = kb.create_task(conn, title="card")
    ended = int(time.time())
    conn.execute(
        "INSERT INTO task_runs (task_id, status, started_at, ended_at, outcome, error, metadata) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (tid, "rate_limited", ended - 30, ended, "rate_limited", None,
         json.dumps({"infrastructure": True})),
    )
    conn.commit()
    tasks = kb.list_tasks(conn)

    at_fill = ke.board_explain(conn, tasks, kanban_cfg={}, now=ended + 10)
    later = ke.board_explain(conn, tasks, kanban_cfg={}, now=ended + 100)

    assert at_fill[tid]["computed_at"] == ended + 10
    assert later[tid]["computed_at"] == ended + 100
    # 600s window, 10s vs 100s elapsed: the countdown follows the read clock.
    assert later[tid]["cooldown"]["seconds_remaining"] == \
        at_fill[tid]["cooldown"]["seconds_remaining"] - 90


def test_memo_restamps_the_abandon_plan_clock(board):
    """``abandon.decided_at`` is stamped per read, not per fill."""
    conn = board
    _fan_in_board(conn, children=2, leaves=2)
    tasks = kb.list_tasks(conn)

    at_fill = ke.board_explain(conn, tasks, kanban_cfg={}, now=1796496000)
    later = ke.board_explain(conn, tasks, kanban_cfg={}, now=1796496500)

    assert {v["abandon"]["decided_at"] for v in at_fill.values()} == {1796496000}
    assert {v["abandon"]["decided_at"] for v in later.values()} == {1796496500}
    # The plan itself is unmoved: only its clock was restamped.
    assert [v["abandon"]["scope"] for v in later.values()] == \
        [v["abandon"]["scope"] for v in at_fill.values()]


def test_memo_invalidates_on_a_new_event(board, monkeypatch):
    """The payload watermark moves on an event that CAN change the payload.

    An unknown kind is not on the inert denylist, so it errs toward recomputing.
    """
    conn = board
    tid, = [kb.create_task(conn, title="card")]
    tasks = kb.list_tasks(conn)

    loads = {"runs": 0}
    real_runs = ke._load_runs
    monkeypatch.setattr(
        ke, "_load_runs",
        lambda c, ids: (loads.__setitem__("runs", loads["runs"] + 1), real_runs(c, ids))[1],
    )

    ke.board_explain(conn, tasks, kanban_cfg={})
    ke.board_explain(conn, tasks, kanban_cfg={})
    assert loads["runs"] == 1

    kb._append_event(conn, tid, "noted", {"n": 1})
    conn.commit()
    ke.board_explain(conn, tasks, kanban_cfg={})
    assert loads["runs"] == 2, "a new task_event must invalidate the memo"


def test_heartbeat_only_window_reuses_the_memo_across_fresh_connections(board, monkeypatch):
    """A heartbeat cannot change a payload, so it must not close the memo window.

    Production shape: ``plugin_api._board_conn`` -> ``kbc.connect()`` opens a fresh
    connection per request. Heartbeats are ~95 % of recent event traffic and write
    only ``last_heartbeat_at``, which no explain field reads. Before the watermark
    was narrowed, the read that follows every heartbeat was a cold one.
    """
    conn = board
    tid = kb.create_task(conn, title="card")
    kb.claim_task(conn, tid)
    tasks = kb.list_tasks(conn)

    loads = {"runs": 0}
    real_runs = ke._load_runs
    monkeypatch.setattr(
        ke, "_load_runs",
        lambda c, ids: (loads.__setitem__("runs", loads["runs"] + 1), real_runs(c, ids))[1],
    )

    with kbc.connect_closing() as reader:
        first = ke.board_explain(reader, tasks, kanban_cfg={}, now=1796496202)
    assert loads["runs"] == 1

    # The heartbeat lands on a DIFFERENT connection, exactly as the dispatcher writes it.
    with kbc.connect_closing() as writer:
        assert kbd.heartbeat_worker(writer, tid)
        assert writer.execute(
            "SELECT COUNT(*) FROM task_events WHERE kind = 'heartbeat' AND task_id = ?",
            (tid,),
        ).fetchone()[0] == 1

    with kbc.connect_closing() as reader:
        second = ke.board_explain(reader, tasks, kanban_cfg={}, now=1796496202)

    assert loads["runs"] == 1, "a heartbeat must not invalidate the payload memo"
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_payload_watermark_query_stays_on_the_partial_index(board):
    """The watermark must not scan the heartbeat history.

    ``_graph_event_id`` runs on every board read. Without the partial index
    ``idx_events_payload_watermark`` its ``MAX(id) ... WHERE kind NOT IN (...)`` walks
    every trailing ``heartbeat`` row: 5 000 heartbeats cost ~55 000 SQLite VM steps per
    call, which ``test_board_read_cost_does_not_grow_with_heartbeat_history`` pins at
    the HTTP layer. The query spells the inert kinds as literals because SQLite only
    matches a partial index against an identical WHERE clause.
    """
    conn = board
    tid = kb.create_task(conn, title="card")
    before = ke._graph_event_id(conn)
    with kb.write_txn(conn):
        conn.executemany(
            "INSERT INTO task_events(task_id, kind, created_at) VALUES (?, 'heartbeat', 1)",
            [(tid,)] * 5000,
        )
    steps = [0]

    def count_steps():
        steps[0] += 100
        return 0

    conn.set_progress_handler(count_steps, 100)
    try:
        after = ke._graph_event_id(conn)
    finally:
        conn.set_progress_handler(None, 0)
    assert after == before, "a heartbeat must not move the payload watermark"
    assert steps[0] <= 1000, (
        f"the watermark query scanned the heartbeat history ({steps[0]} VM steps): "
        "the partial index idx_events_payload_watermark was not used"
    )


@pytest.mark.parametrize("kind", ke._PAYLOAD_INERT_EVENT_KINDS)
def test_inert_event_kinds_do_not_move_the_payload_watermark(board, kind):
    """Every denylisted kind is inert *at the watermark*, not just by convention."""
    conn = board
    tid = kb.create_task(conn, title="card")
    before = ke._graph_event_id(conn)
    kb._append_event(conn, tid, kind, {"n": 1})
    conn.commit()
    assert ke._graph_event_id(conn) == before


def test_watermark_moves_on_each_kind_that_can_change_the_payload(board):
    """Status / run-finalisation / link events all move the watermark."""
    conn = board
    tid = kb.create_task(conn, title="card")
    before = ke._graph_event_id(conn)
    for kind in ("status", "completed", "crashed", "linked", "unlinked", "edited"):
        kb._append_event(conn, tid, kind, {"n": 1})
        conn.commit()
        after = ke._graph_event_id(conn)
        assert after is not None and before is not None and after > before, kind
        before = after


def test_a_relevant_event_from_another_connection_busts_the_memo(board, monkeypatch):
    """Fresh-connection pattern: a foreign commit WITH an event is seen.

    This is the protection the dashboard actually has. ``PRAGMA data_version``
    cannot provide it (a per-request connection never sees another connection's
    bump), which is why the memo key no longer carries it.
    """
    conn = board
    tid = kb.create_task(conn, title="card")
    tasks = kb.list_tasks(conn)

    loads = {"runs": 0}
    real_runs = ke._load_runs
    monkeypatch.setattr(
        ke, "_load_runs",
        lambda c, ids: (loads.__setitem__("runs", loads["runs"] + 1), real_runs(c, ids))[1],
    )

    with kbc.connect_closing() as reader:
        first = ke.board_explain(reader, tasks, kanban_cfg={})
    assert first[tid]["blocking_children"] == []
    assert loads["runs"] == 1

    with kbc.connect_closing() as writer:
        kb.block_task(writer, tid, reason="needs input", kind="needs_input")

    with kbc.connect_closing() as reader:
        second = ke.board_explain(reader, tasks, kanban_cfg={})

    assert loads["runs"] == 2, "a relevant event must invalidate the memo"
    assert second[tid]["abandon"]["root_status"] == "blocked"


def test_a_commit_with_no_event_is_the_documented_residual(board, monkeypatch):
    """The one residual: a write that appends NO ``task_events`` row.

    The dashboard opens a fresh connection per request, so ``PRAGMA data_version``
    cannot invalidate the memo for it (only a connection already open across the
    foreign commit sees the bump — previously the memo keyed on that and the
    invalidation never ran in production). Everything the API writes appends an
    event; a raw out-of-band UPDATE does not. It can therefore leave the memo one
    window stale, and ``_reset_explain_memo()`` is the escape hatch. This test
    pins the residual so a change that widens it is visible.
    """
    conn = board
    tid = kb.create_task(conn, title="card")
    tasks = kb.list_tasks(conn)

    loads = {"runs": 0}
    real_runs = ke._load_runs
    monkeypatch.setattr(
        ke, "_load_runs",
        lambda c, ids: (loads.__setitem__("runs", loads["runs"] + 1), real_runs(c, ids))[1],
    )

    with kbc.connect_closing() as reader:
        first = ke.board_explain(reader, tasks, kanban_cfg={})
    assert first[tid]["retry_budget"]["used"] == 0

    db_file = next(
        r[2] for r in conn.execute("PRAGMA database_list").fetchall() if r[1] == "main"
    )
    other = sqlite3.connect(db_file)
    try:
        other.execute("UPDATE tasks SET consecutive_failures = 7 WHERE id = ?", (tid,))
        other.commit()
    finally:
        other.close()

    with kbc.connect_closing() as reader:
        second = ke.board_explain(reader, tasks, kanban_cfg={})

    assert loads["runs"] == 1, "a no-event commit leaves the memo in place (residual)"
    assert second[tid]["retry_budget"]["used"] == 0  # stale by design, until the next event

    ke._reset_explain_memo()
    with kbc.connect_closing() as reader:
        third = ke.board_explain(reader, tasks, kanban_cfg={})
    assert third[tid]["retry_budget"]["used"] == 7, "_reset_explain_memo is the escape hatch"
