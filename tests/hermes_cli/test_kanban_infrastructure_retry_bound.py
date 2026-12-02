"""Bounded admission retries: past the streak limit the card is charged, not parked as host loss.

A host-caused worker death is booked with ``infrastructure: true`` so the card's retry budget is
never spent on the host's fault. That rule had no upper bound: the same card could lose its
admission forever, spaced by the respawn cooldown, and never reach a human — measured on this board,
161 ``execution_unknown`` crash bookings, one card alone taking 8 in 50 minutes, every one of them
with ``consecutive_failures`` untouched.

Past ``ADMISSION_MAX_INFRASTRUCTURE_STREAK`` consecutive host losses of ONE card the streak has stopped being
evidence about the host (a live gateway does not lose the same card's admission five times running)
and become a card that cannot be admitted at all: the budget is charged, the streak is named in the
error, and the breaker parks it. This is the exhausted-budget path; the arms inside the limit keep
today's behaviour, asserted by ``test_kanban_infrastructure_class.py``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_failure_class as kc
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER

WALL_EU = "Kanban owner refused: Kanban execution unknown; retained by owner"


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    return home


def _claim_dead_worker(conn, tid: str, pid: int, wall: str) -> None:
    host = kb._claimer_id().split(":", 1)[0]
    kb.claim_task(conn, tid, claimer=f"{host}:w{pid}")
    conn.execute(
        "UPDATE tasks SET worker_pid=?, worker_started_at=NULL, workspace_kind='scratch', "
        "workspace_path=? WHERE id=?",
        (pid, None, tid),
    )
    conn.commit()
    log = kb.worker_log_path(tid)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write("Session: test-session\n")
        f.write(f"{wall}\n")
        f.write(f"\n{KANBAN_WORKER_EXIT_TRAILER}1\n")


def _seed_host_losses(conn, tid: str, count: int) -> None:
    """Closed host-caused runs: the history ``_infrastructure_streak_before`` walks."""
    now = int(time.time())
    for index in range(count):
        conn.execute(
            "INSERT INTO task_runs (task_id, status, started_at, ended_at, outcome, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (tid, "crashed", now - 600 + index, now - 300 + index, "crashed",
             json.dumps({"infrastructure": True, "infrastructure_class": "execution_unknown"})),
        )
    conn.commit()


def _latest_run(conn, tid: str):
    return conn.execute(
        "SELECT outcome, error, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
        (tid,),
    ).fetchone()


def test_the_streak_limit_charges_the_budget_and_parks_the_card(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="admission-exhausted", assignee="a")
        _seed_host_losses(conn, tid, kc.ADMISSION_MAX_INFRASTRUCTURE_STREAK)
        _claim_dead_worker(conn, tid, 4242, WALL_EU)

        assert tid in kbd.detect_crashed_workers(conn)

        run = _latest_run(conn, tid)
        meta = kb._json_dict(run["metadata"])
        task = kb.get_task(conn, tid)
        streak = kc.ADMISSION_MAX_INFRASTRUCTURE_STREAK + 1

        assert meta["infrastructure_exhausted"] == streak
        assert "infrastructure" not in meta, "an exhausted streak is no longer booked as host loss"
        assert meta["infrastructure_class"] == "execution_unknown"
        assert (task.last_failure_error or "").startswith(
            f"[admission retries exhausted after {streak} host-caused attempts]"
        ), "the operator must see the exhausted ladder, not a bare worker output"
        assert task.consecutive_failures == 1, "the exhausted attempt must spend the card's budget"
        assert task.status == "blocked"
        assert kb._has_sticky_block(conn, tid), "the breaker must hold it for an operator"
        gave_up = [
            kb._json_dict(row["payload"])
            for row in conn.execute(
                "SELECT payload FROM task_events WHERE task_id=? AND kind='gave_up' ORDER BY id", (tid,)
            )
        ]
        assert gave_up and gave_up[-1]["infrastructure_exhausted"] == streak
        assert gave_up[-1]["sticky"] is True


def test_one_loss_inside_the_limit_keeps_the_budget_untouched(kanban_home):
    """The bound must not disturb the first attempts: a single host loss is still free."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="admission-first-loss", assignee="a")
        _claim_dead_worker(conn, tid, 4243, WALL_EU)

        kbd.detect_crashed_workers(conn)

        meta = kb._json_dict(_latest_run(conn, tid)["metadata"])
        task = kb.get_task(conn, tid)
        assert meta["infrastructure"] is True
        assert meta["infrastructure_streak"] == 1
        assert "infrastructure_exhausted" not in meta
        assert task.consecutive_failures == 0
        assert task.status == "ready"


def test_an_exhausted_admission_that_admitted_nothing_charges_the_card(kanban_home):
    """The submitter's bounded ladder gave up — so this attempt is the CARD's, not the host's.

    ``kanban_worker_client`` prints its exhaustion behind the host-loss wrapper
    (``Kanban owner refused: ...``), which is how it was still booked as an unexplained infra loss
    with the retry budget untouched: every unrecognised wrapper fell through to
    ``owner_refused_other`` -> ``infrastructure=True``. Having admitted nothing, it must charge.
    """
    wall = (
        "Kanban owner refused: Kanban admission refused 5 times, nothing was admitted: "
        "storage_unavailable"
    )
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="admission-ladder-exhausted", assignee="a")
        _claim_dead_worker(conn, tid, 4245, wall)

        assert tid in kbd.detect_crashed_workers(conn)

        meta = kb._json_dict(_latest_run(conn, tid)["metadata"])
        task = kb.get_task(conn, tid)
        assert "infrastructure" not in meta, "an admission that admitted nothing is not host loss"
        assert "infrastructure_exhausted" not in meta
        assert task.consecutive_failures == 1, "the exhausted attempt must spend the card's budget"
        assert task.status == "ready", "the card is retried on its own budget, never parked as host"
        assert "nothing was admitted" in (task.last_failure_error or "")
