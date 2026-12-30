"""Worker guardrails: per-run budgets, graceful checkpoint stop, and context ceiling.

Behaviour contracts, not source-shape checks: every assertion drives the public helpers
and observes the board/row state or returned handoff.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import worker_guardrails as wg


def _agent(**attrs):
    base = {
        "session_prompt_tokens": 0,
        "session_completion_tokens": 0,
        "session_id": "session-1",
        "quiet_mode": True,
        "session_cwd": None,
        "_interrupt_requested": False,
        "context_compressor": SimpleNamespace(context_length=None, threshold_tokens=10_000),
        "compression_enabled": False,
    }
    base.update(attrs)
    return SimpleNamespace(**base)


@pytest.fixture
def board(tmp_path, monkeypatch):
    """Isolated board + pinned worker env (never the operator's ~/.hermes)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import kanban_db as kb

    db_path = home / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
    kb.init_db(db_path=db_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    from hermes_cli import kanban_db_connect as kbc

    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(
            conn, title="guardrail task", assignee="builder", workspace_kind="scratch",
        )
        kb.claim_task(conn, tid, claimer="test-claim-lock")
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    return {"db": db_path, "task_id": tid, "workspace": workspace, "home": home}


def _claim_next_attempt(board):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    with kbc.connect_closing(board["db"]) as conn:
        assert kb.claim_task(conn, board["task_id"], claimer="test-claim-lock") is not None


def test_guardrail_stop_reason_is_machine_readable_and_distinct_from_failures():
    """Guardrail stops classify by stop_reason; crashes, plain timeouts, completions do not."""
    assert wg.classify_guardrail_stop("timed_out", {"stop_reason": "worker_budget"}) == "worker_budget"
    assert wg.classify_guardrail_stop(
        "timed_out", json.dumps({"stop_reason": "worker_context_ceiling"})
    ) == "worker_context_ceiling"
    # Legacy rows written before stop_reason existed still classify by their guardrail key.
    assert wg.classify_guardrail_stop("timed_out", {"guardrail": "worker_budget"}) == "worker_budget"
    assert wg.classify_guardrail_stop("gave_up", {"stop_reason": "worker_budget"}) == "worker_budget"

    assert wg.classify_guardrail_stop("timed_out", {}) is None  # non-guardrail timeout
    assert wg.classify_guardrail_stop("crashed", {}) is None
    assert wg.classify_guardrail_stop("crashed", {"infrastructure": True}) is None
    assert wg.classify_guardrail_stop("crashed", {"stop_reason": "worker_budget"}) is None
    assert wg.classify_guardrail_stop("completed", {"stop_reason": "worker_budget"}) is None
    assert wg.classify_guardrail_stop("timed_out", {"stop_reason": "wall_seconds"}) is None
    assert wg.classify_guardrail_stop("timed_out", "not-json") is None


def test_guardrail_continuation_bound_escalates_and_keeps_metadata(board):
    """Resumable checkpoints: N requeues without failure charge, then blocked + gave_up."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli.kanban_db_guardrail import (
        DEFAULT_GUARDRAIL_MAX_CONTINUATIONS,
        GUARDRAIL_CONTINUATIONS_EXHAUSTED,
    )

    messages = [{"role": "user", "content": "work"}]
    limit = DEFAULT_GUARDRAIL_MAX_CONTINUATIONS
    for n in range(1, limit + 1):
        agent = _agent(worker_budget=wg.WorkerBudget(max_tokens=10, max_wall_seconds=600))
        wg.finish_worker_budget_stop(agent, messages=messages, reason="worker_budget_exhausted(tokens)")
        with kbc.connect_closing(board["db"]) as conn:
            task = kb.get_task(conn, board["task_id"])
            run = conn.execute(
                "SELECT outcome, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
                (board["task_id"],),
            ).fetchone()
        meta = json.loads(run["metadata"])
        assert run["outcome"] == "timed_out"
        assert task.status == "ready" and task.consecutive_failures == 0
        assert meta["stop_reason"] == "worker_budget"
        assert wg.classify_guardrail_stop(run["outcome"], meta) == "worker_budget"
        assert meta["guardrail_continuation"] == n
        assert meta["guardrail_max_continuations"] == limit
        assert meta["resume_state"]["session_id"] == "session-1"
        _claim_next_attempt(board)

    # The (N+1)th guardrail stop exhausts the bound: deliberate blocked + gave_up, sticky.
    agent = _agent(worker_budget=wg.WorkerBudget(max_tokens=10, max_wall_seconds=600))
    wg.finish_worker_budget_stop(agent, messages=messages, reason="worker_budget_exhausted(tokens)")
    with kbc.connect_closing(board["db"]) as conn:
        task = kb.get_task(conn, board["task_id"])
        run = conn.execute(
            "SELECT outcome, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (board["task_id"],),
        ).fetchone()
        event = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (board["task_id"],),
        ).fetchone()
    assert task.status == "blocked" and task.consecutive_failures == 0
    assert (task.last_failure_error or "").startswith(f"[{GUARDRAIL_CONTINUATIONS_EXHAUSTED}]")
    assert run["outcome"] == "gave_up"
    meta = json.loads(run["metadata"])
    assert meta["guardrail"] == "worker_budget"
    assert meta["stop_reason"] == "worker_budget"
    assert meta["guardrail_continuations_exhausted"] is True
    assert meta["exhausted_reason"] == GUARDRAIL_CONTINUATIONS_EXHAUSTED
    assert meta["resume_state"]["session_id"] == "session-1"
    assert event["kind"] == "gave_up"
    payload = json.loads(event["payload"])
    assert payload["sticky"] is True and payload["exhausted_reason"] == GUARDRAIL_CONTINUATIONS_EXHAUSTED


def test_unblock_after_guardrail_exhaustion_grants_fresh_continuation_budget(board):
    """A deliberate operator unblock resets the continuation epoch (like consecutive_failures)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli.kanban_db_guardrail import resolve_guardrail_max_continuations

    messages = [{"role": "user", "content": "work"}]
    limit = resolve_guardrail_max_continuations()
    for _ in range(limit + 1):
        agent = _agent(worker_budget=wg.WorkerBudget(max_tokens=10, max_wall_seconds=600))
        wg.finish_worker_budget_stop(
            agent, messages=messages, reason="worker_budget_exhausted(tokens)"
        )
        with kbc.connect_closing(board["db"]) as conn:
            still_retryable = kb.get_task(conn, board["task_id"]).status == "ready"
        if still_retryable:
            _claim_next_attempt(board)

    with kbc.connect_closing(board["db"]) as conn:
        assert kb.get_task(conn, board["task_id"]).status == "blocked"
        assert kb.unblock_task(conn, board["task_id"]) is True
        task = kb.get_task(conn, board["task_id"])
    assert task.status == "ready" and task.consecutive_failures == 0

    _claim_next_attempt(board)
    agent = _agent(worker_budget=wg.WorkerBudget(max_tokens=10, max_wall_seconds=600))
    wg.finish_worker_budget_stop(agent, messages=messages, reason="worker_budget_exhausted(tokens)")
    with kbc.connect_closing(board["db"]) as conn:
        task = kb.get_task(conn, board["task_id"])
        run = conn.execute(
            "SELECT outcome, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (board["task_id"],),
        ).fetchone()
    meta = json.loads(run["metadata"])
    assert task.status == "ready" and task.consecutive_failures == 0
    assert run["outcome"] == "timed_out"
    assert meta["guardrail_continuation"] == 1


def test_genuine_crash_and_plain_timeout_still_charge_failures(board):
    """Crashes and non-guardrail timeouts keep the failure_limit: 2 circuit breaker."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli.kanban_constants import DEFAULT_FAILURE_LIMIT
    from hermes_cli.kanban_db_dispatch import _record_task_failure

    with kbc.connect_closing(board["db"]) as conn:
        assert _record_task_failure(
            conn, board["task_id"], "worker exited rc=1", outcome="crashed",
            release_claim=True, end_run=True,
        ) is False
        task = kb.get_task(conn, board["task_id"])
        run = conn.execute(
            "SELECT outcome, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (board["task_id"],),
        ).fetchone()
    assert task.status == "ready" and task.consecutive_failures == 1
    meta = json.loads(run["metadata"])
    assert "stop_reason" not in meta
    assert wg.classify_guardrail_stop(run["outcome"], meta) is None

    with kbc.connect_closing(board["db"]) as conn:
        assert kb.claim_task(conn, board["task_id"], claimer="test-claim-lock") is not None
        assert _record_task_failure(
            conn, board["task_id"], "exceeded max_runtime_seconds", outcome="timed_out",
            release_claim=True, end_run=True,
        ) is True
        task = kb.get_task(conn, board["task_id"])
    assert task.status == "blocked"
    assert task.consecutive_failures == DEFAULT_FAILURE_LIMIT


def test_guardrail_max_continuations_config_key_is_default_three_and_loads(board, tmp_path, monkeypatch):
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.kanban_db_guardrail import (
        DEFAULT_GUARDRAIL_MAX_CONTINUATIONS,
        resolve_guardrail_max_continuations,
    )

    assert DEFAULT_CONFIG["kanban"]["guardrail_max_continuations"] == 3
    assert resolve_guardrail_max_continuations() == DEFAULT_GUARDRAIL_MAX_CONTINUATIONS == 3
    assert resolve_guardrail_max_continuations(0) == 0  # first stop escalates
    assert resolve_guardrail_max_continuations(5) == 5
    assert resolve_guardrail_max_continuations(-2) == 0
    assert resolve_guardrail_max_continuations("bogus") == DEFAULT_GUARDRAIL_MAX_CONTINUATIONS
    assert resolve_guardrail_max_continuations(True) == DEFAULT_GUARDRAIL_MAX_CONTINUATIONS

    cfg_home = tmp_path / "cfg-home"
    cfg_home.mkdir()
    (cfg_home / "config.yaml").write_text("kanban:\n  guardrail_max_continuations: 1\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(cfg_home))
    assert resolve_guardrail_max_continuations() == 1


@pytest.mark.allow_real_home_io
def test_guardrail_checkpoint_requeues_dirty_worktree_untouched(board, tmp_path, monkeypatch):
    """Requeue preserves the worktree (no cleanup/reset) and the resume comment states the diff.

    Drives real ``git`` subprocesses. The marker lets the live-system guard's launcher probe
    read the ``manifest.json`` beside a worktree when the suite itself runs from a linked
    worktree inside the real Hermes install (the probe is read-only and never touches state).
    """
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_workspace as kbw

    repo = tmp_path / "project"

    def git(*args):
        result = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    repo.mkdir()
    git("init", "-b", "main")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    git("add", "README.md")
    git("commit", "-m", "init")
    wt = repo / ".worktrees" / "t_guardrail_wt"
    kbw._ensure_git_worktree(repo, wt, "wt/t_guardrail_wt")
    dirty = wt / "notes.txt"
    dirty.write_text("uncommitted work\n", encoding="utf-8")
    with kbc.connect_closing(board["db"]) as conn:
        tid = kb.create_task(
            conn, title="worktree guardrail", assignee="builder",
            workspace_kind="worktree", workspace_path=str(wt), branch_name="wt/t_guardrail_wt",
        )
        assert kb.claim_task(conn, tid, claimer="test-claim-lock") is not None
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(wt))

    agent = _agent(worker_budget=wg.WorkerBudget(max_tokens=10, max_wall_seconds=600))
    wg.finish_worker_budget_stop(
        agent, messages=[{"role": "user", "content": "continue"}],
        reason="worker_budget_exhausted(tokens)",
    )
    assert dirty.read_text(encoding="utf-8") == "uncommitted work\n"
    with kbc.connect_closing(board["db"]) as conn:
        task = kb.get_task(conn, tid)
        comments = kb.list_comments(conn, tid)
        run = conn.execute(
            "SELECT outcome, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (tid,),
        ).fetchone()
    assert task.status == "ready" and task.consecutive_failures == 0
    assert task.workspace_kind == "worktree" and task.workspace_path == str(wt)
    resolved, branch = kbw._resolve_worktree_workspace_ungated(task)
    assert resolved.resolve() == wt.resolve() and branch == "wt/t_guardrail_wt"
    assert dirty.exists()
    assert any(
        "uncommitted workspace diff:" in c.body and "1 untracked" in c.body for c in comments
    )
    meta = json.loads(run["metadata"])
    assert run["outcome"] == "timed_out" and meta["stop_reason"] == "worker_budget"
    assert "1 untracked" in meta["resume_state"]["workspace_diff"]


# ── budget resolution and accounting ─────────────────────────────────────────

def test_defaults_are_safe_and_overridable():
    b = wg.resolve_worker_budget(config={}, env={})
    assert b.max_tokens == wg.DEFAULT_MAX_TOKENS > 0
    assert b.max_api_calls == wg.DEFAULT_MAX_API_CALLS > 0
    assert b.max_tool_calls == wg.DEFAULT_MAX_TOOL_CALLS > 0
    assert b.max_wall_seconds == wg.DEFAULT_MAX_WALL_SECONDS > 0

    env = {
        "HERMES_WORKER_MAX_TOKENS": "12345",
        "HERMES_WORKER_MAX_API_CALLS": "7",
        "HERMES_WORKER_MAX_TOOL_CALLS": "0",  # explicit off disables this cap
        "HERMES_WORKER_MAX_WALL_SECONDS": "90.5",
    }
    b2 = wg.resolve_worker_budget(config={}, env=env)
    assert (b2.max_tokens, b2.max_api_calls, b2.max_tool_calls, b2.max_wall_seconds) == (
        12345, 7, None, 90.5,
    )

    cfg = {"kanban": {"worker_budget": {"max_tokens": 999, "max_api_calls": 3}}}
    b3 = wg.resolve_worker_budget(config=cfg, env={})
    assert b3.max_tokens == 999 and b3.max_api_calls == 3

    # Task runtime tightens wall-clock (both explicit arg and env pin), reserving the graceful
    # checkpoint headroom before the dispatcher's max-runtime SIGTERM deadline.
    tight = wg.resolve_worker_budget(config={}, env={}, task_max_runtime=45)
    assert 0 < tight.max_wall_seconds < 45
    assert tight.max_wall_seconds == pytest.approx(45 - wg.graceful_checkpoint_headroom(45))
    assert wg.resolve_worker_budget(
        config={"kanban": {"worker_budget": {"max_wall_seconds": 30}}}, env={}, task_max_runtime=600
    ).max_wall_seconds == 30
    pinned_env = wg.resolve_worker_budget(
        config={}, env={"HERMES_KANBAN_MAX_RUNTIME_SECONDS": "120"}
    )
    assert 0 < pinned_env.max_wall_seconds < 120
    assert pinned_env.max_wall_seconds == pytest.approx(120 - wg.graceful_checkpoint_headroom(120))
    # An explicitly disabled wall cap stays disabled even when the card pins a runtime.
    assert wg.resolve_worker_budget(
        config={"kanban": {"worker_budget": {"max_wall_seconds": 0}}},
        env={}, task_max_runtime=600,
    ).max_wall_seconds is None

    c = wg.resolve_worker_context_ceiling(config={}, env={})
    assert c == wg.DEFAULT_CONTEXT_CEILING_TOKENS
    assert wg.resolve_worker_context_ceiling(config={"kanban": {"worker_context_ceiling_tokens": 0}}, env={}) is None
    assert wg.resolve_worker_context_ceiling(config={}, env={"HERMES_WORKER_CONTEXT_CEILING_TOKENS": "64000"}) == 64000


def test_budget_exhaustion_caps_and_soft_threshold():
    b = wg.WorkerBudget(max_tokens=1000, max_api_calls=10, max_tool_calls=5, max_wall_seconds=100)
    b.start(now=100.0)
    b.observe_tokens(799)
    assert b.exceeded(now=110.0) is None
    assert b.soft_hit(now=110.0) is None
    b.observe_tokens(800)
    assert b.soft_hit(now=110.0) == "tokens"
    assert b.exceeded(now=110.0) is None
    b.observe_tokens(1000)
    assert b.exceeded(now=110.0) == "tokens"

    b2 = wg.WorkerBudget(max_tokens=None, max_api_calls=2, max_tool_calls=None, max_wall_seconds=None)
    b2.start(now=0.0)
    b2.record_api_call()
    b2.record_api_call()
    assert b2.exceeded(now=1.0) == "api_calls"

    b3 = wg.WorkerBudget(max_tokens=None, max_api_calls=None, max_tool_calls=3, max_wall_seconds=None)
    b3.record_tool_calls(2)
    assert b3.exceeded() is None
    b3.record_tool_calls(1)
    assert b3.exceeded() == "tool_calls"

    b4 = wg.WorkerBudget(max_tokens=None, max_api_calls=None, max_tool_calls=None, max_wall_seconds=10)
    b4.start(now=50.0)
    assert b4.exceeded(now=59.0) is None
    assert b4.exceeded(now=60.0) == "wall_seconds"


def test_graceful_wall_checkpoint_fires_before_dispatcher_kill_deadline():
    """Scout defect D2: the worker's wall stop precedes enforce_max_runtime's SIGTERM.

    The dispatcher kills at ``task_runs.started_at + max_runtime_seconds``; the worker anchors
    its budget to that same instant (``HERMES_KANBAN_RUN_STARTED_AT``) and reserves a checkpoint
    headroom plus the spawn-to-init lag already elapsed.
    """
    run_started = 1_700_000_000.0
    runtime = 600
    init_lag = 12.0
    env = {
        "HERMES_KANBAN_MAX_RUNTIME_SECONDS": str(runtime),
        "HERMES_KANBAN_RUN_STARTED_AT": str(int(run_started)),
    }
    headroom = wg.graceful_checkpoint_headroom(runtime)
    assert headroom > 0
    budget = wg.resolve_worker_budget(config={}, env=env, now_epoch=run_started + init_lag)
    assert 0 < budget.max_wall_seconds < runtime - init_lag

    # Worker-init anchored budget: the graceful stop lands strictly before the kill deadline,
    # and exactly one headroom before it.
    checkpoint_epoch = run_started + init_lag + budget.max_wall_seconds
    kill_epoch = run_started + runtime
    assert checkpoint_epoch == pytest.approx(kill_epoch - headroom)
    assert checkpoint_epoch < kill_epoch
    # The iteration-boundary check does not fire early and fires at the aligned deadline.
    budget.start(now=0.0)
    assert budget.exceeded(now=budget.max_wall_seconds - 0.5) is None
    assert budget.exceeded(now=budget.max_wall_seconds) == "wall_seconds"

    # Without the run-start anchor (older worker env) the headroom alone still stops earlier.
    unanchored = wg.resolve_worker_budget(
        config={}, env={"HERMES_KANBAN_MAX_RUNTIME_SECONDS": str(runtime)}
    )
    assert 0 < unanchored.max_wall_seconds < runtime

    # A card pinning a very short runtime still gets a positive checkpoint window.
    tiny = wg.resolve_worker_budget(
        config={}, env={"HERMES_KANBAN_MAX_RUNTIME_SECONDS": "30"}
    )
    assert 0 < tiny.max_wall_seconds < 30

    # A worker that initialises past its aligned budget keeps a minimal positive cap (never
    # re-enables as 0 = disabled); the next iteration boundary checkpoints immediately.
    late = wg.resolve_worker_budget(
        config={},
        env={"HERMES_KANBAN_MAX_RUNTIME_SECONDS": "60", "HERMES_KANBAN_RUN_STARTED_AT": "1699999900"},
        now_epoch=1_700_000_000.0,
    )
    assert late.max_wall_seconds == pytest.approx(0.1)


def test_guardrail_checkpoint_metadata_survives_failure_limit_gave_up(board):
    """Scout defect D3: a guardrail stop that escalates keeps metadata on the gave_up run row.

    The escalation comes from the guardrail continuation bound, not from failure_limit — the
    card's consecutive_failures stays untouched even when pre-seeded near failure_limit.
    """
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli.kanban_constants import DEFAULT_FAILURE_LIMIT
    from hermes_cli.kanban_db_guardrail import (
        GUARDRAIL_CONTINUATIONS_EXHAUSTED,
        resolve_guardrail_max_continuations,
    )

    with kbc.connect_closing(board["db"]) as conn, kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET consecutive_failures = ? WHERE id = ?",
            (DEFAULT_FAILURE_LIMIT - 1, board["task_id"]),
        )
    messages = [{"role": "user", "content": "work"}]
    for _ in range(resolve_guardrail_max_continuations()):
        agent = _agent(worker_budget=wg.WorkerBudget(max_tokens=10, max_wall_seconds=600))
        wg.finish_worker_budget_stop(
            agent, messages=messages, reason="worker_budget_exhausted(tokens)"
        )
        _claim_next_attempt(board)
    agent = _agent(worker_budget=wg.WorkerBudget(max_tokens=10, max_wall_seconds=600))
    wg.finish_worker_budget_stop(
        agent, messages=messages, reason="worker_budget_exhausted(tokens)"
    )
    with kbc.connect_closing(board["db"]) as conn:
        run = conn.execute(
            "SELECT outcome, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (board["task_id"],),
        ).fetchone()
        task = kb.get_task(conn, board["task_id"])
    assert run["outcome"] == "gave_up"
    run_meta = json.loads(run["metadata"])
    assert run_meta["guardrail"] == "worker_budget"
    assert run_meta["resume_state"]["session_id"] == "session-1"
    assert run_meta["exhausted_reason"] == GUARDRAIL_CONTINUATIONS_EXHAUSTED
    assert task.status == "blocked"
    assert task.consecutive_failures == DEFAULT_FAILURE_LIMIT - 1


def test_iteration_helpers_arm_only_for_owned_worker(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    plain = _agent()
    assert wg.init_worker_guardrails(plain, {}) is None
    assert not hasattr(plain, "worker_budget")

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_worker")
    worker = _agent()
    budget = wg.init_worker_guardrails(worker, {"kanban": {"worker_budget": {"max_api_calls": 1}}})
    assert isinstance(budget, wg.WorkerBudget) and budget.max_api_calls == 1
    # Idempotent on the same agent (gateway caches agents across turns).
    assert wg.init_worker_guardrails(worker, {}) is budget
    assert worker.worker_budget.max_api_calls == 1

    assert wg.check_worker_budget_for_iteration(worker) is None
    wg.note_worker_api_call(worker)
    assert wg.check_worker_budget_for_iteration(worker) == "worker_budget_exhausted(api_calls)"


def test_wrapup_notice_injected_once_into_tool_tail(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_wrap")
    agent = _agent()
    wg.init_worker_guardrails(agent, {"kanban": {"worker_budget": {"max_tokens": 1000}}})
    agent.session_prompt_tokens = 900  # >= 80%
    messages = [
        {"role": "user", "content": "do the task"},
        {"role": "assistant", "content": "working"},
        {"role": "tool", "name": "terminal", "content": "tool output"},
    ]
    assert wg.maybe_inject_worker_budget_wrapup(agent, messages) is True
    assert "worker budget wrap-up" in messages[-1]["content"]
    assert "kanban_comment" in messages[-1]["content"]
    assert messages[1]["content"] == "working"  # never mutates an older cached row
    assert len(messages) == 3  # never a synthetic user/system row

    before = messages[-1]["content"]
    assert wg.maybe_inject_worker_budget_wrapup(agent, messages) is False
    assert messages[-1]["content"] == before

    # A persisted tool row is cached: no in-place rewrite.
    agent2 = _agent()
    wg.init_worker_guardrails(agent2, {"kanban": {"worker_budget": {"max_tokens": 1000}}})
    agent2.session_prompt_tokens = 950
    from agent.context_compressor import _DB_PERSISTED_MARKER

    persisted = [{"role": "tool", "content": "old", _DB_PERSISTED_MARKER: True}]
    assert wg.maybe_inject_worker_budget_wrapup(agent2, persisted) is False
    assert persisted[0]["content"] == "old"


# ── graceful stop / resume handoff ───────────────────────────────────────────

def test_graceful_budget_stop_preserves_deliverables_and_board_resume(board):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    workspace = board["workspace"]
    deliverable = workspace / "report.md"
    deliverable.write_text("the deliverable survives\n", encoding="utf-8")
    messages = [
        {"role": "user", "content": "produce report.md"},
        {"role": "assistant", "content": "writing", "tool_calls": [
            {"id": "1", "type": "function", "function": {
                "name": "write_file",
                "arguments": json.dumps({"path": "report.md", "content": "the deliverable survives\n"}),
            }},
        ]},
        {"role": "tool", "name": "write_file", "content": '{"success": true}'},
    ]
    agent = _agent(
        worker_budget=wg.WorkerBudget(max_tokens=10, max_api_calls=2, max_tool_calls=5, max_wall_seconds=600),
        session_prompt_tokens=12,
        session_completion_tokens=3,
    )
    agent._turn_file_mutation_paths = {str(deliverable)}

    handoff = wg.finish_worker_budget_stop(
        agent, messages=messages, reason="worker_budget_exhausted(tokens)"
    )
    assert "Worker guardrail stop" in handoff and "worker_budget" in handoff
    assert str(workspace) in handoff
    assert str(deliverable.resolve()) in handoff
    assert "resume checkpoint" in handoff.lower()
    assert deliverable.read_text(encoding="utf-8") == "the deliverable survives\n"

    meta = agent._worker_guardrail_stop
    assert meta["kind"] == "worker_budget" and meta["persisted"] is True
    assert str(deliverable.resolve()) in meta["deliverables"]

    with kbc.connect_closing(board["db"]) as conn:
        comments = kb.list_comments(conn, board["task_id"])
        assert any("Worker guardrail stop" in c.body and "Resume state" in c.body for c in comments)
        assert any("report.md" in c.body for c in comments)
        run = conn.execute(
            "SELECT outcome, status, error, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (board["task_id"],),
        ).fetchone()
        assert run["outcome"] == "timed_out" and run["status"] == "timed_out"
        assert "Worker guardrail stop" in (run["error"] or "")
        run_meta = json.loads(run["metadata"])
        assert run_meta["guardrail"] == "worker_budget"
        assert run_meta["stop_reason"] == "worker_budget"
        assert run_meta["guardrail_continuation"] == 1
        assert run_meta["resume_state"]["session_id"] == "session-1"
        assert str(deliverable.resolve()) in run_meta["resume_state"]["deliverables"]
        task = kb.get_task(conn, board["task_id"])
        assert task.status == "ready"  # resumable checkpoint requeue
        assert task.consecutive_failures == 0  # guardrail stops never charge the breaker
        assert task.claim_lock is None

    # The next attempt's worker context carries the resume checkpoint.
    with kbc.connect_closing(board["db"]) as conn:
        ctx = kb.build_worker_context(conn, board["task_id"])
    assert "Worker guardrail stop" in ctx and "report.md" in ctx

    # Idempotent: a second finalize path never writes a duplicate checkpoint.
    assert wg.finish_worker_budget_stop(agent, messages=messages, reason=agent._worker_guardrail_stop["reason"])
    with kbc.connect_closing(board["db"]) as conn:
        assert len([c for c in kb.list_comments(conn, board["task_id"]) if "Worker guardrail stop" in c.body]) == 1


def test_budget_stop_via_finalizer_resolver(board):
    from agent.turn_finalizer import _resolve_budget_fallback

    messages = [{"role": "user", "content": "work"}, {"role": "assistant", "content": "partial note"}]
    agent = _agent(worker_budget=wg.WorkerBudget(max_tokens=1), session_prompt_tokens=5)
    final_response, reason, preserved, interrupted = _resolve_budget_fallback(
        agent, final_response=None, api_call_count=3, interrupted=False, failed=False,
        messages=messages, _turn_exit_reason="worker_budget_exhausted(tokens)",
        _pending_verification_response=None, _pending_verification_response_previewed=False,
        logger=logging.getLogger(__name__),
    )
    assert reason == "worker_budget_exhausted(tokens)"
    assert preserved is False and interrupted is False
    assert "Worker guardrail stop" in final_response
    assert agent._worker_guardrail_stop["persisted"] is True


# ── enforced context ceiling + checkpoint/resume ─────────────────────────────

class _FakeVerdict:
    def __init__(self, messages, *, pressure_attempts=0):
        self.action = "fallthrough"
        self.result = None
        self.pending_moa_prepared_request = None
        self.messages = messages
        self.active_system_prompt = "sys"
        self.conversation_history = None
        self.api_call_count = 2
        self.compression_attempts = pressure_attempts
        self.max_compression_attempts = 3
        self.final_response = None
        self.failed = False
        self._turn_exit_reason = "unknown"
        self._compression_timeout_exhausted = False
        self._preflight_compression_blocked = False
        self._provider_overflow_recovery_pending = False
        self._last_preflight_pressure = None


def test_context_ceiling_passes_under_ceiling_and_compacts_over_it(monkeypatch):
    from agent import conversation_compression

    monkeypatch.setattr(
        conversation_compression, "conversation_history_after_compression",
        lambda agent, messages, history: history,
    )
    messages = [{"role": "user", "content": "x" * 500}, {"role": "assistant", "content": "y"}]
    compressed = [{"role": "user", "content": "summary"}]
    calls = []

    def fake_compress(msgs, system_message, **kwargs):
        calls.append(kwargs["trigger"])
        return compressed, "compact-sys"

    agent = _agent(
        worker_context_ceiling_tokens=1000,
        compression_enabled=True,
        _compress_context=fake_compress,
        iteration_budget=SimpleNamespace(refund=lambda: None),
        _worker_ceiling_compactions=0,
    )
    under = _FakeVerdict(messages)
    assert wg.enforce_worker_context_ceiling(
        agent, under, request_pressure_tokens=999, system_message="sys", effective_task_id="t"
    ) is under
    assert under.action == "fallthrough" and calls == []

    over = _FakeVerdict(messages)
    out = wg.enforce_worker_context_ceiling(
        agent, over, request_pressure_tokens=1500, system_message="sys", effective_task_id="t"
    )
    assert out.action == "continue"
    assert out.messages is compressed and out.active_system_prompt == "compact-sys"
    assert calls == ["worker_ceiling"]
    assert out.api_call_count == 1  # the unspent pre-API iteration was refunded
    assert agent._worker_ceiling_compactions == 1


def test_context_ceiling_stops_with_checkpoint_when_compaction_cannot_shrink(board, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    deliverable = board["workspace"] / "notes.md"
    deliverable.write_text("saved before ceiling stop\n", encoding="utf-8")
    messages = [
        {"role": "user", "content": "long task"},
        {"role": "assistant", "content": "partial", "tool_calls": [
            {"id": "1", "type": "function", "function": {
                "name": "write_file", "arguments": json.dumps({"path": "notes.md"}),
            }},
        ]},
        {"role": "tool", "name": "write_file", "content": "ok"},
    ]
    agent = _agent(
        worker_context_ceiling_tokens=500,
        compression_enabled=True,
        _compress_context=lambda msgs, sysmsg, **kw: (msgs, "sys"),  # no progress
        iteration_budget=SimpleNamespace(refund=lambda: None),
        _worker_ceiling_compactions=2,  # compaction budget already spent
    )
    v = _FakeVerdict(messages)
    out = wg.enforce_worker_context_ceiling(
        agent, v, request_pressure_tokens=900, system_message="sys", effective_task_id="t"
    )
    assert out.action == "break" and out.failed is True
    assert out._turn_exit_reason == "worker_context_ceiling(500)"
    assert "Worker guardrail stop" in out.final_response
    assert "worker_context_ceiling" in out.final_response
    assert deliverable.read_text(encoding="utf-8") == "saved before ceiling stop\n"
    assert out.api_call_count == 1
    meta = agent._worker_guardrail_stop
    assert meta["kind"] == "worker_context_ceiling" and meta["persisted"] is True
    assert str(deliverable.resolve()) in meta["deliverables"]
    with kbc.connect_closing(board["db"]) as conn:
        comments = kb.list_comments(conn, board["task_id"])
        assert any("worker_context_ceiling" in c.body for c in comments)
        run = conn.execute(
            "SELECT outcome, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (board["task_id"],),
        ).fetchone()
        assert run["outcome"] == "timed_out"
        run_meta = json.loads(run["metadata"])
        assert run_meta["stop_reason"] == "worker_context_ceiling"
        assert wg.classify_guardrail_stop(run["outcome"], run_meta) == "worker_context_ceiling"
        task = kb.get_task(conn, board["task_id"])
        assert task.status == "ready" and task.consecutive_failures == 0


def test_context_ceiling_disabled_or_window_bounded():
    agent = _agent(worker_context_ceiling_tokens=100_000,
                   context_compressor=SimpleNamespace(context_length=80_000))
    # 75% of an 80k window = 60k, tighter than the configured ceiling.
    assert wg.effective_worker_context_ceiling(agent) == 60_000
    agent2 = _agent(worker_context_ceiling_tokens=0,
                    context_compressor=SimpleNamespace(context_length=None))
    assert wg.effective_worker_context_ceiling(agent2) is None
    # Non-worker agents (no armed guardrails) are never subject to a ceiling.
    plain = _agent(context_compressor=SimpleNamespace(context_length=200_000))
    assert wg.effective_worker_context_ceiling(plain) is None


def test_worker_no_execute_code_path_uses_scriptfile(tmp_path):
    """The worker's permitted Python path (a script file) runs with no execute_code tool."""
    import contextlib
    import io
    import runpy

    from hermes_cli.kanban_worker_prelude import build_worker_prelude

    prelude = build_worker_prelude(title="Fix gateway timeout", body="Adjust the retry timer.")
    assert "python3 <scriptfile>" in prelude
    assert "`execute_code`" in prelude and "auto-denied" in prelude
    assert "`python3 <scriptfile>` (permitted)" in prelude
    script = tmp_path / "probe.py"
    script.write_text("print('scriptfile-ok')\n", encoding="utf-8")
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        runpy.run_path(str(script), run_name="__main__")
    assert buffer.getvalue().strip() == "scriptfile-ok"


def test_config_defaults_declare_worker_guardrail_keys():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    kanban = DEFAULT_CONFIG["kanban"]
    assert kanban["worker_budget"]["max_tokens"] > 0
    assert kanban["worker_budget"]["max_api_calls"] > 0
    assert kanban["worker_budget"]["max_tool_calls"] > 0
    assert kanban["worker_budget"]["max_wall_seconds"] > 0
    assert kanban["worker_context_ceiling_tokens"] > 0
    assert kanban["guardrail_max_continuations"] == 3


def test_worker_budget_override_precedence_profile_over_kind_over_global():
    """Opt-in per-profile and per-workspace_kind caps resolve profile > kind > global; env wins."""
    config = {"kanban": {"worker_budget": {
        "max_tokens": 7_000_000,
        "max_api_calls": 100,
        "max_tool_calls": 300,
        "max_wall_seconds": 3000,
        "per_workspace_kind": {
            "worktree": {"max_tokens": 9_000_000, "max_api_calls": 150},
            "scratch": {"max_tokens": 4_000_000, "max_tool_calls": 0},
        },
        "per_profile": {
            "builder": {"max_tokens": 12_000_000, "max_tool_calls": 500},
        },
    }}}
    env = {"HERMES_PROFILE": "builder", "HERMES_KANBAN_WORKSPACE_KIND": "worktree"}
    budget = wg.resolve_worker_budget(config=config, env=env)
    assert budget.max_tokens == 12_000_000  # per_profile beats per_workspace_kind and global
    assert budget.max_api_calls == 150  # per_workspace_kind beats the global config cap
    assert budget.max_tool_calls == 500  # per_profile beats the global config cap
    assert budget.max_wall_seconds == 3000  # set by neither override map -> global config

    # A profile without an entry falls back to its workspace_kind entry.
    kind_only = wg.resolve_worker_budget(
        config=config, env={"HERMES_PROFILE": "reviewer", "HERMES_KANBAN_WORKSPACE_KIND": "worktree"}
    )
    assert kind_only.max_tokens == 9_000_000
    assert kind_only.max_api_calls == 150
    assert kind_only.max_tool_calls == 300

    # Neither override matches -> the global config caps apply.
    global_only = wg.resolve_worker_budget(
        config=config, env={"HERMES_PROFILE": "reviewer", "HERMES_KANBAN_WORKSPACE_KIND": "dir"}
    )
    assert (
        global_only.max_tokens, global_only.max_api_calls,
        global_only.max_tool_calls, global_only.max_wall_seconds,
    ) == (7_000_000, 100, 300, 3000)

    # Explicit 0 at the winning level disables that cap instead of falling through.
    disabled = wg.resolve_worker_budget(
        config=config, env={"HERMES_PROFILE": "reviewer", "HERMES_KANBAN_WORKSPACE_KIND": "scratch"}
    )
    assert disabled.max_tokens == 4_000_000
    assert disabled.max_tool_calls is None

    # Explicit arguments resolve over the env fallback; HERMES_WORKER_* still wins over maps.
    explicit = wg.resolve_worker_budget(config=config, env={}, profile="builder", workspace_kind="worktree")
    assert explicit.max_tokens == 12_000_000
    enved = wg.resolve_worker_budget(config=config, env={**env, "HERMES_WORKER_MAX_TOKENS": "2000000"})
    assert enved.max_tokens == 2_000_000

    # With no overrides configured, the shipped global defaults are returned unchanged.
    defaults = wg.resolve_worker_budget(config={"kanban": {"worker_budget": {}}}, env={})
    assert (
        defaults.max_tokens, defaults.max_api_calls,
        defaults.max_tool_calls, defaults.max_wall_seconds,
    ) == (8_000_000, 120, 400, 3600)


def test_worker_budget_overrides_are_opt_in_and_global_defaults_unchanged(tmp_path, monkeypatch):
    """No profile ships a raised cap: DEFAULT_CONFIG keeps today's caps and empty override maps."""
    from hermes_cli.config import load_config
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    kanban = DEFAULT_CONFIG["kanban"]
    budget = kanban["worker_budget"]
    assert (
        budget["max_tokens"], budget["max_api_calls"],
        budget["max_tool_calls"], budget["max_wall_seconds"],
    ) == (8_000_000, 120, 400, 3600)
    assert kanban["worker_context_ceiling_tokens"] == 160_000
    assert budget["per_profile"] == {}
    assert budget["per_workspace_kind"] == {}

    # A user config.yaml override loads through the same loader the worker init path
    # receives and resolves for the spawned profile / workspace_kind.
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (home / "config.yaml").write_text(
        "kanban:\n"
        "  worker_budget:\n"
        "    per_profile:\n"
        "      builder:\n"
        "        max_tokens: 10000000\n"
        "    per_workspace_kind:\n"
        "      scratch:\n"
        "        max_tokens: 6000000\n",
        encoding="utf-8",
    )
    config = load_config()
    assert config["kanban"]["worker_budget"]["max_tokens"] == 8_000_000  # global default preserved
    builder_scratch = wg.resolve_worker_budget(
        config=config, env={"HERMES_PROFILE": "builder", "HERMES_KANBAN_WORKSPACE_KIND": "scratch"}
    )
    assert builder_scratch.max_tokens == 10_000_000
    scout_scratch = wg.resolve_worker_budget(
        config=config, env={"HERMES_PROFILE": "scout", "HERMES_KANBAN_WORKSPACE_KIND": "scratch"}
    )
    assert scout_scratch.max_tokens == 6_000_000
