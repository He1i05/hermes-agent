"""Guardrail-stop measurement report: read-only aggregation over a hermetic fixture DB.

Contract: the report helper opens its SQLite file ``mode=ro`` with ``PRAGMA query_only=ON``
(the DB bytes and absence of sidecar files prove it), counts guardrail stops by stop reason
over the window, reports what each stopped run had consumed, splits blocked/gave_up
outcomes by class, and breaks down by profile and workspace_kind. The CLI subcommand never
auto-initialises or creates a board DB.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_guardrail_report as report

BASE = int(datetime(2026, 1, 15, tzinfo=timezone.utc).timestamp())
SINCE = "2026-01-15T00:00:00Z"
UNTIL = "2026-01-16T00:00:00Z"


def _usage(tokens: int, api: int, tools: int, wall: float) -> dict:
    return {
        "tokens": {"used": tokens, "limit": 8_000_000},
        "api_calls": {"used": api, "limit": 120},
        "tool_calls": {"used": tools, "limit": 400},
        "wall_seconds": {"used": wall, "limit": 3600},
    }


_TASKS = [
    ("t_fx_a", "guardrail checkpoints", "builder", "ready", "worktree"),
    ("t_fx_b", "scratch-stop card", "builder", "ready", "scratch"),
    ("t_fx_c", "context-ceiling card", "scout", "ready", "worktree"),
    ("t_fx_d", "blocked card", "reviewer", "blocked", "dir"),
    ("t_fx_old", "pre-window card", "scout", "ready", "scratch"),
]

# (id, task_id, profile, status, started_at, ended_at, outcome, metadata, error, summary)
_RUNS = [
    # t_fx_a: worker_budget continuation (timed_out) then exhausted (gave_up), then done.
    (101, "t_fx_a", "builder", "timed_out", BASE + 10, BASE + 3610, "timed_out",
     {"stop_reason": "worker_budget", "guardrail": "worker_budget",
      "guardrail_continuation": 1, "guardrail_max_continuations": 3,
      "resume_state": {"usage": _usage(3_000_000, 40, 100, 1800.0)}},
     "Worker guardrail stop (worker_budget): tokens 3000000 >= 8000000", None),
    (102, "t_fx_a", "builder", "gave_up", BASE + 3611, BASE + 7211, "gave_up",
     {"stop_reason": "worker_budget", "guardrail": "worker_budget",
      "guardrail_continuation": 4, "guardrail_max_continuations": 3,
      "exhausted_reason": "guardrail_continuations_exhausted",
      "guardrail_continuations_exhausted": True, "sticky": True,
      "resume_state": {"usage": _usage(8_100_000, 118, 390, 3500.0)}},
     "[guardrail_continuations_exhausted] Worker guardrail stop (worker_budget): "
     "tokens 8100000 >= 8000000 (3 guardrail continuation(s) used)", None),
    (103, "t_fx_a", "builder", "done", BASE + 8000, BASE + 8100, "completed",
     {}, None, "landed"),
    # t_fx_b: api_calls cap stop in a scratch workspace.
    (201, "t_fx_b", "builder", "timed_out", BASE + 100, BASE + 1300, "timed_out",
     {"stop_reason": "worker_budget", "guardrail": "worker_budget",
      "resume_state": {"usage": _usage(8_050_000, 121, 402, 1200.0)}},
     "Worker guardrail stop (worker_budget): api_calls 121 >= 120", None),
    # t_fx_c: context-ceiling stop; task_runs.profile NULL -> falls back to task.assignee.
    (301, "t_fx_c", None, "timed_out", BASE + 200, BASE + 1100, "timed_out",
     {"stop_reason": "worker_context_ceiling", "guardrail": "worker_context_ceiling",
      "resume_state": {"usage": _usage(7_500_000, 12, 30, 900.0)}},
     "Worker guardrail stop (worker_context_ceiling): request does not fit 160000", None),
    # t_fx_d: non-guardrail gave_up (card class) and blocked (infrastructure class).
    (401, "t_fx_d", "reviewer", "gave_up", BASE + 300, BASE + 900, "gave_up",
     {"failures": 2},
     "pid 99 exited cleanly (rc=0) without a terminal kanban call "
     "(kanban_complete, kanban_block) — protocol violation.", None),
    (402, "t_fx_d", "reviewer", "blocked", BASE + 1000, BASE + 1200, "blocked",
     {"failures": 1},
     "pid 100 exited with code 1 Worker's last output: "
     "'Kanban owner refused: Gateway connection failed; no local fallback'", None),
    # Orphan task row (LEFT JOIN): profile from the run, workspace_kind unknown.
    (501, "t_fx_gone", "ghost", "timed_out", BASE + 400, BASE + 1500, "timed_out",
     {"stop_reason": "worker_budget", "guardrail": "worker_budget",
      "resume_state": {"usage": {"tokens": {"used": 4_000_000, "limit": 8_000_000}}}},
     "Worker guardrail stop (worker_budget): tokens 4000000 >= 8000000", None),
    # Outside the 2026-01-15 window: must not appear in the report.
    (601, "t_fx_old", "scout", "timed_out", BASE - 86_500, BASE - 86_400, "timed_out",
     {"stop_reason": "worker_budget", "guardrail": "worker_budget",
      "resume_state": {"usage": _usage(8_000_000, 120, 400, 3600.0)}},
     "Worker guardrail stop (worker_budget): tokens 8000000 >= 8000000", None),
]


def build_fixture_db(path: Path) -> Path:
    """Write a hermetic Kanban board DB covering every guardrail-stop shape the report reads."""
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(str(path) + suffix).unlink(missing_ok=True)
    kb.init_db(db_path=path)
    conn = sqlite3.connect(path)
    try:
        conn.executemany(
            "INSERT INTO tasks (id, title, assignee, status, created_at, workspace_kind) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [(tid, title, assignee, status, BASE - 1000, kind)
             for tid, title, assignee, status, kind in _TASKS],
        )
        conn.executemany(
            "INSERT INTO task_runs (id, task_id, profile, status, started_at, ended_at, "
            "outcome, metadata, error, summary) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (rid, tid, profile, status, started, ended, outcome,
                 json.dumps(meta), error, summary)
                for rid, tid, profile, status, started, ended, outcome, meta, error, summary in _RUNS
            ],
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
    finally:
        conn.close()
    for suffix in ("-wal", "-shm", "-journal"):
        Path(str(path) + suffix).unlink(missing_ok=True)
    return path


@pytest.fixture
def fixture_db(tmp_path):
    return build_fixture_db(tmp_path / "kanban-fixture.db")


def test_report_aggregates_stops_consumption_outcomes_and_breakdowns(fixture_db):
    payload = report.build_guardrail_report(fixture_db, since=SINCE, until=UNTIL)

    assert payload["window"]["since"] == BASE and payload["window"]["until"] == BASE + 86400
    assert payload["window"]["days"] == 1.0
    assert payload["terminal_runs"] == 8  # pre-window run 601 excluded

    stops = payload["guardrail_stops"]
    assert stops["total"] == 5
    assert stops["by_reason"] == {"worker_budget": 4, "worker_context_ceiling": 1}
    assert stops["by_reason_outcome"] == {
        "worker_budget": {"gave_up": 1, "timed_out": 3},
        "worker_context_ceiling": {"timed_out": 1},
    }

    budget_usage = stops["consumption_at_stop"]["worker_budget"]
    assert budget_usage["stops"] == 4 and budget_usage["with_usage"] == 4
    tokens = budget_usage["usage"]["tokens"]
    assert tokens["n"] == 4  # run 501 only carried tokens, so api/tools/wall have n=3
    assert tokens["total"] == 23_150_000
    assert tokens["mean"] == 5_787_500
    assert tokens["max"] == 8_100_000
    assert budget_usage["usage"]["api_calls"]["n"] == 3
    assert budget_usage["usage"]["api_calls"]["max"] == 121
    assert budget_usage["usage"]["tool_calls"]["max"] == 402
    assert budget_usage["usage"]["wall_seconds"]["max"] == 3500
    ceiling_usage = stops["consumption_at_stop"]["worker_context_ceiling"]
    assert ceiling_usage["stops"] == 1
    assert ceiling_usage["usage"]["tokens"]["max"] == 7_500_000

    assert payload["outcomes_by_class"] == {
        "blocked": {"total": 1, "by_class": {"infrastructure": 1}},
        "gave_up": {"total": 2, "by_class": {"card": 1, "guardrail": 1}},
    }

    assert payload["by_profile"] == {
        "builder": {"runs": 4, "guardrail_stops": 3, "by_reason": {"worker_budget": 3},
                    "gave_up": 1, "blocked": 0},
        "ghost": {"runs": 1, "guardrail_stops": 1, "by_reason": {"worker_budget": 1},
                  "gave_up": 0, "blocked": 0},
        "reviewer": {"runs": 2, "guardrail_stops": 0, "by_reason": {},
                     "gave_up": 1, "blocked": 1},
        "scout": {"runs": 1, "guardrail_stops": 1, "by_reason": {"worker_context_ceiling": 1},
                  "gave_up": 0, "blocked": 0},
    }
    assert payload["by_workspace_kind"] == {
        "dir": {"runs": 2, "guardrail_stops": 0, "by_reason": {}, "gave_up": 1, "blocked": 1},
        "scratch": {"runs": 1, "guardrail_stops": 1, "by_reason": {"worker_budget": 1},
                    "gave_up": 0, "blocked": 0},
        "unknown": {"runs": 1, "guardrail_stops": 1, "by_reason": {"worker_budget": 1},
                    "gave_up": 0, "blocked": 0},
        "worktree": {"runs": 4, "guardrail_stops": 3,
                     "by_reason": {"worker_budget": 2, "worker_context_ceiling": 1},
                     "gave_up": 1, "blocked": 0},
    }


def test_report_window_excludes_runs_outside_the_range(fixture_db):
    """A later window sees only the old run; an empty window reports zero stops."""
    later = report.build_guardrail_report(
        fixture_db, since="2026-01-14T00:00:00Z", until="2026-01-14T23:59:59Z"
    )
    assert later["terminal_runs"] == 1
    assert later["guardrail_stops"]["total"] == 1
    assert list(later["by_profile"]) == ["scout"]

    empty = report.build_guardrail_report(
        fixture_db, since="2025-12-01T00:00:00Z", until="2025-12-02T00:00:00Z"
    )
    assert empty["terminal_runs"] == 0
    assert empty["guardrail_stops"]["total"] == 0
    assert empty["by_profile"] == {} and empty["by_workspace_kind"] == {}


def test_report_is_read_only(fixture_db):
    """The helper opens the DB read-only: bytes unchanged, no sidecar files, writes refused."""
    before = hashlib.sha256(fixture_db.read_bytes()).hexdigest()
    report.build_guardrail_report(fixture_db, since=SINCE, until=UNTIL)
    assert hashlib.sha256(fixture_db.read_bytes()).hexdigest() == before
    for suffix in ("-wal", "-shm", "-journal"):
        assert not Path(str(fixture_db) + suffix).exists()

    conn = report._connect_readonly(fixture_db)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM task_runs")
    finally:
        conn.close()


def test_report_cli_renders_human_and_json(fixture_db, capsys):
    assert report.main(["--db", str(fixture_db), "--since", SINCE, "--until", UNTIL, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["guardrail_stops"]["total"] == 5
    assert payload["outcomes_by_class"]["gave_up"] == {"total": 2, "by_class": {"card": 1, "guardrail": 1}}

    assert report.main(["--db", str(fixture_db), "--since", SINCE, "--until", UNTIL]) == 0
    text = capsys.readouterr().out
    assert "Guardrail stops: 5" in text
    assert "worker_budget" in text and "worker_context_ceiling" in text
    assert "tokens mean 5,787,500 max 8,100,000" in text
    assert "gave_up  total 2 — card=1, guardrail=1" in text
    assert "By profile:" in text and "By workspace_kind:" in text
    assert "builder" in text and "worktree" in text


def test_report_cli_errors_and_never_creates_a_missing_db(tmp_path, capsys):
    missing = tmp_path / "no-such-board.db"
    assert report.main(["--db", str(missing)]) == 2
    assert "kanban DB not found" in capsys.readouterr().err
    assert not missing.exists()

    db = build_fixture_db(tmp_path / "board.db")
    assert report.main(["--db", str(db), "--days", "0"]) == 2
    assert "--days must be a positive number" in capsys.readouterr().err
    assert report.main(["--db", str(db), "--since", UNTIL, "--until", SINCE]) == 2
    assert "--since must not be after --until" in capsys.readouterr().err


def test_kanban_cli_guardrail_report_is_read_only_and_routes_json(fixture_db, tmp_path):
    """`hermes kanban guardrail-report` dispatches before auto-init: never creates a DB."""
    from hermes_cli import kanban as kc

    out = kc.run_slash(f"guardrail-report --db {fixture_db} --since {SINCE} --until {UNTIL} --json")
    payload = json.loads(out)
    assert payload["guardrail_stops"]["by_reason"]["worker_budget"] == 4
    assert payload["window"]["days"] == 1.0

    missing = tmp_path / "missing-board.db"
    message = kc.run_slash(f"guardrail-report --db {missing}")
    assert "kanban DB not found" in message
    assert not missing.exists()
