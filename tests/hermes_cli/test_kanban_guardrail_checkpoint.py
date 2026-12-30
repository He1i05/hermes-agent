"""Hermetic-board end-to-end regression tests for resumable guardrail checkpoints.

Every test builds a throwaway ``HERMES_HOME`` + kanban DB under ``tmp_path``, drives the
real dispatcher tick with a fake spawn, and exercises the real worker guardrail stop
paths (token cap / context ceiling) plus the genuine crash/timeout failure circuit.
No live board, no real worker process, no network.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import worker_guardrails as wg
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER

DEFAULT_FAILURE_LIMIT = 2
GUARDRAIL_MAX_CONTINUATIONS = 3
GUARDRAIL_EXHAUSTED = "guardrail_continuations_exhausted"
FAKE_WORKER_PID = 70001
MESSAGES = [{"role": "user", "content": "continue the implementation"}]
GUARDRAIL_KINDS = ["worker_budget", "worker_context_ceiling"]


@pytest.fixture
def board(tmp_path, monkeypatch, all_assignees_spawnable):
    """Isolated board + dead-PID liveness pinned false (no real worker is probed)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(home / "kanban.db"))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.delenv("HERMES_KANBAN_BRANCH", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    return SimpleNamespace(home=home, db=home / "kanban.db", tmp=tmp_path)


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


class _FakeVerdict:
    def __init__(self, messages):
        self.action = "fallthrough"
        self.result = None
        self.pending_moa_prepared_request = None
        self.messages = messages
        self.active_system_prompt = "sys"
        self.conversation_history = None
        self.api_call_count = 2
        self.compression_attempts = 0
        self.max_compression_attempts = 3
        self.final_response = None
        self.failed = False
        self._turn_exit_reason = "unknown"
        self._compression_timeout_exhausted = False
        self._preflight_compression_blocked = False
        self._provider_overflow_recovery_pending = False
        self._last_preflight_pressure = None


def _latest_run(conn, tid):
    return conn.execute(
        "SELECT outcome, error, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
        (tid,),
    ).fetchone()


def _latest_event(conn, tid):
    return conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id=? ORDER BY id DESC LIMIT 1",
        (tid,),
    ).fetchone()


def _fake_spawn(spawns, *, pid=FAKE_WORKER_PID, on_spawn=None):
    def spawn(task, workspace, board=None):
        spawns.append(SimpleNamespace(task_id=task.id, workspace=str(workspace)))
        if on_spawn is not None:
            on_spawn(task, Path(workspace))
        return pid

    return spawn


def _new_scratch_task():
    with kbc.connect() as conn:
        return kb.create_task(
            conn, title="guardrail checkpoint", assignee="builder", workspace_kind="scratch",
        )


def _git_env(tmp: Path) -> dict:
    env = dict(os.environ)
    env.update({
        "HOME": str(tmp),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Hermes Test",
        "GIT_AUTHOR_EMAIL": "test@hermes.invalid",
        "GIT_COMMITTER_NAME": "Hermes Test",
        "GIT_COMMITTER_EMAIL": "test@hermes.invalid",
    })
    return env


def _git(cwd: Path, env: dict, *args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True,
    )
    return done.stdout.strip()


def _new_worktree_task(board):
    """A task pinned to a real linked git worktree on its own branch."""
    tmp = board.tmp
    repo = tmp / "repo"
    repo.mkdir()
    env = _git_env(tmp)
    _git(repo, env, "init", "-q", "-b", "main")
    (repo / "README.md").write_text("seed\n", encoding="utf-8")
    _git(repo, env, "add", "README.md")
    _git(repo, env, "commit", "-q", "-m", "seed")
    branch = "wt/guardrail-checkpoint"
    worktree = (repo / ".worktrees" / "guardrail").resolve()
    kbw._ensure_git_worktree(repo, worktree, branch)
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="guardrail worktree task", assignee="builder",
            workspace_kind="worktree", workspace_path=str(worktree), branch_name=branch,
        )
    return tid, repo, worktree, env, branch


def _write_exit_trailer(tid: str, rc: int) -> None:
    log = kb.worker_log_path(tid)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(
            "the model said something\n\nResume this session with:\n"
            f"  hermes --resume x\n\n{KANBAN_WORKER_EXIT_TRAILER}{rc}\n"
        )


def _arm_runtime_limit(conn, tid: str, seconds: int) -> None:
    """Backdate the active run so ``enforce_max_runtime`` sees an elapsed cap."""
    old = int(time.time()) - 600
    conn.execute(
        "UPDATE tasks SET max_runtime_seconds = ?, started_at = ? WHERE id = ?",
        (seconds, old, tid),
    )
    conn.execute(
        "UPDATE task_runs SET started_at = ? "
        "WHERE id = (SELECT current_run_id FROM tasks WHERE id = ?)",
        (old, tid),
    )
    conn.commit()


def _stop_worker(monkeypatch, tid: str, workspace: str, *, kind: str) -> None:
    """Run one worker guardrail stop against the pinned hermetic board."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    if kind == "worker_budget":
        agent = _agent(worker_budget=wg.WorkerBudget(max_tokens=10, max_wall_seconds=600))
        wg.finish_worker_budget_stop(
            agent, messages=MESSAGES, reason="worker_budget_exhausted(tokens)",
        )
        return
    verdict = _FakeVerdict(MESSAGES)
    agent = _agent(
        worker_context_ceiling_tokens=500,
        iteration_budget=SimpleNamespace(refund=lambda: None),
        _worker_ceiling_compactions=0,
    )
    out = wg.enforce_worker_context_ceiling(
        agent, verdict, request_pressure_tokens=1500, system_message="sys",
        effective_task_id=tid,
    )
    assert out.action == "break" and out.failed is True
    assert out._turn_exit_reason == "worker_context_ceiling(500)"


def _fill_worktree(task, workspace: Path) -> None:
    """Uncommitted work left behind by the first worker attempt."""
    (workspace / "README.md").write_text("seed\nworker edit\n", encoding="utf-8")
    (workspace / "module.py").write_text("print('wip')\n", encoding="utf-8")


@pytest.mark.allow_real_home_io
@pytest.mark.parametrize("kind", GUARDRAIL_KINDS)
def test_guardrail_checkpoint_requeues_past_failure_limit_and_next_dispatch_resumes(
    board, monkeypatch, kind,
):
    """Token-cap and context-ceiling stops requeue without charging failures; work survives."""
    tid, _repo, worktree, _env, _branch = _new_worktree_task(board)
    # One genuine failure is already booked (failure_limit=2): a guardrail stop must not
    # charge the counter, so the card stays ready instead of tripping the breaker.
    with kbc.connect() as conn:
        conn.execute("UPDATE tasks SET consecutive_failures = 1 WHERE id = ?", (tid,))
        conn.commit()

    spawns: list = []
    with kbc.connect() as conn:
        # One genuine failure booked before + two guardrail stops = three failed attempts,
        # past failure_limit=2, yet the card never blocks and never charges the counter.
        for attempt in (1, 2):
            dispatched = kbd.dispatch_once(
                conn, spawn_fn=_fake_spawn(spawns, on_spawn=_fill_worktree),
                failure_limit=DEFAULT_FAILURE_LIMIT,
            )
            assert [t for t, *_ in dispatched.spawned] == [tid]
            assert spawns[-1].workspace == str(worktree)

            _stop_worker(monkeypatch, tid, spawns[-1].workspace, kind=kind)

            task = kb.get_task(conn, tid)
            run = _latest_run(conn, tid)
            comments = kb.list_comments(conn, tid)
            assert task.status == "ready", f"attempt {attempt} must requeue to ready"
            assert task.consecutive_failures == 1
            assert task.claim_lock is None
            assert run["outcome"] == "timed_out"
            meta = json.loads(run["metadata"])
            assert meta["stop_reason"] == kind and meta["guardrail"] == kind
            assert meta["guardrail_continuation"] == attempt
            assert meta["guardrail_max_continuations"] == GUARDRAIL_MAX_CONTINUATIONS
            assert "1 changed (+1/-0); 1 untracked" in meta["resume_state"]["workspace_diff"]
            assert any(f"Worker guardrail stop — {kind}" in c.body for c in comments)
            # The worktree and its diff are untouched by the checkpoint requeue.
            assert (worktree / "README.md").read_text(encoding="utf-8") == "seed\nworker edit\n"
            assert (worktree / "module.py").read_text(encoding="utf-8") == "print('wip')\n"

        # The next dispatch claims the same card and its worker reads the resume comment.
        resumed = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn(spawns), failure_limit=DEFAULT_FAILURE_LIMIT,
        )
        assert [t for t, *_ in resumed.spawned] == [tid]
        assert spawns[2].workspace == str(worktree)
        ctx = kb.build_worker_context(conn, tid)
    assert f"Worker guardrail stop — {kind}" in ctx
    assert "Continue in this workspace from the on-disk state" in ctx
    assert "uncommitted workspace diff: 1 changed (+1/-0); 1 untracked" in ctx


@pytest.mark.parametrize("kind", GUARDRAIL_KINDS)
def test_guardrail_continuation_bound_escalates_to_blocked_gave_up(board, monkeypatch, kind):
    """After the default N=3 continuations the (N+1)th guardrail stop parks the card."""
    tid = _new_scratch_task()
    spawns: list = []
    fake = _fake_spawn(spawns)
    with kbc.connect() as conn:
        for n in range(1, GUARDRAIL_MAX_CONTINUATIONS + 1):
            res = kbd.dispatch_once(conn, spawn_fn=fake, failure_limit=DEFAULT_FAILURE_LIMIT)
            assert [t for t, *_ in res.spawned] == [tid], f"continuation {n} must dispatch"
            _stop_worker(monkeypatch, tid, spawns[-1].workspace, kind=kind)
            task = kb.get_task(conn, tid)
            run = _latest_run(conn, tid)
            meta = json.loads(run["metadata"])
            assert task.status == "ready" and task.consecutive_failures == 0
            assert run["outcome"] == "timed_out"
            assert meta["stop_reason"] == kind and meta["guardrail"] == kind
            assert meta["guardrail_continuation"] == n
            assert meta["guardrail_max_continuations"] == GUARDRAIL_MAX_CONTINUATIONS

        res = kbd.dispatch_once(conn, spawn_fn=fake, failure_limit=DEFAULT_FAILURE_LIMIT)
        assert [t for t, *_ in res.spawned] == [tid]
        _stop_worker(monkeypatch, tid, spawns[-1].workspace, kind=kind)

        task = kb.get_task(conn, tid)
        run = _latest_run(conn, tid)
        event = _latest_event(conn, tid)
        meta = json.loads(run["metadata"])
        payload = json.loads(event["payload"])
        assert task.status == "blocked"
        assert task.consecutive_failures == 0  # deliberate exhaustion, not a failure counter
        assert (task.last_failure_error or "").startswith(f"[{GUARDRAIL_EXHAUSTED}]")
        assert run["outcome"] == "gave_up"
        assert meta["stop_reason"] == kind and meta["guardrail"] == kind
        assert meta["guardrail_continuation"] == GUARDRAIL_MAX_CONTINUATIONS + 1
        assert meta["guardrail_continuations_exhausted"] is True
        assert meta["exhausted_reason"] == GUARDRAIL_EXHAUSTED
        assert event["kind"] == "gave_up"
        assert payload["sticky"] is True
        assert payload["exhausted_reason"] == GUARDRAIL_EXHAUSTED
        assert payload["trigger_outcome"] == "timed_out"

        # Sticky: a generous failure_limit cannot auto-promote the parked card, and the
        # dispatcher does not respawn it on the next tick.
        assert kb.recompute_ready(conn, failure_limit=10) == 0
        parked = kbd.dispatch_once(conn, spawn_fn=_fake_spawn([]), failure_limit=10)
        assert parked.spawned == []
        assert kb.get_task(conn, tid).status == "blocked"
    assert len(spawns) == GUARDRAIL_MAX_CONTINUATIONS + 1


def test_genuine_crash_charges_failure_counter_and_blocks(board):
    """A real worker crash still increments consecutive_failures and trips at limit 2."""
    tid = _new_scratch_task()
    spawns: list = []
    with kbc.connect() as conn:
        first = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn(spawns), failure_limit=DEFAULT_FAILURE_LIMIT,
        )
        assert [t for t, *_ in first.spawned] == [tid]
        _write_exit_trailer(tid, rc=1)

        second = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn(spawns), failure_limit=DEFAULT_FAILURE_LIMIT,
        )
        assert [t for t, *_ in second.spawned] == [tid]  # crash #1 booked; card retried
        task = kb.get_task(conn, tid)
        assert task.status == "running" and task.consecutive_failures == 1

        _write_exit_trailer(tid, rc=1)
        third = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn(spawns), failure_limit=DEFAULT_FAILURE_LIMIT,
        )
        task = kb.get_task(conn, tid)
        run = _latest_run(conn, tid)
        event = _latest_event(conn, tid)
        payload = json.loads(event["payload"])
    assert third.spawned == []
    assert len(spawns) == 2
    assert task.status == "blocked"
    assert task.consecutive_failures == DEFAULT_FAILURE_LIMIT
    assert GUARDRAIL_EXHAUSTED not in (task.last_failure_error or "")
    assert run["outcome"] == "crashed"
    assert event["kind"] == "gave_up"
    assert payload["trigger_outcome"] == "crashed"


def test_non_guardrail_timeout_charges_failure_counter_and_blocks(board):
    """A plain max-runtime timeout is not a guardrail stop and still trips the breaker."""
    tid = _new_scratch_task()
    spawns: list = []
    with kbc.connect() as conn:
        first = kbd.dispatch_once(conn, spawn_fn=_fake_spawn(spawns))
        assert [t for t, *_ in first.spawned] == [tid]
        _arm_runtime_limit(conn, tid, seconds=10)
        assert kbd.enforce_max_runtime(conn, signal_fn=lambda *_a: None) == [tid]
        task = kb.get_task(conn, tid)
        assert task.status == "ready" and task.consecutive_failures == 1

        second = kbd.dispatch_once(conn, spawn_fn=_fake_spawn(spawns))
        assert [t for t, *_ in second.spawned] == [tid]
        _arm_runtime_limit(conn, tid, seconds=10)
        assert kbd.enforce_max_runtime(conn, signal_fn=lambda *_a: None) == [tid]
        task = kb.get_task(conn, tid)
        run = _latest_run(conn, tid)
        event = _latest_event(conn, tid)
        payload = json.loads(event["payload"])
    assert len(spawns) == 2
    assert task.status == "blocked"
    assert task.consecutive_failures == DEFAULT_FAILURE_LIMIT
    assert GUARDRAIL_EXHAUSTED not in (task.last_failure_error or "")
    assert run["outcome"] == "timed_out"
    assert event["kind"] == "gave_up"
    assert payload["trigger_outcome"] == "timed_out"
    assert "guardrail" not in payload and "stop_reason" not in payload


@pytest.mark.allow_real_home_io
def test_resumed_dispatch_reuses_existing_worktree_diff(board, monkeypatch):
    """After a checkpoint the second dispatch reuses the same worktree and its uncommitted diff."""
    tid, repo, worktree, git_env, branch = _new_worktree_task(board)
    spawns: list = []

    def first_attempt_work(_task, workspace: Path) -> None:
        if len(spawns) == 1:
            _fill_worktree(_task, workspace)

    fake = _fake_spawn(spawns, on_spawn=first_attempt_work)
    with kbc.connect() as conn:
        first = kbd.dispatch_once(conn, spawn_fn=fake, failure_limit=DEFAULT_FAILURE_LIMIT)
        assert [t for t, *_ in first.spawned] == [tid]
        _stop_worker(monkeypatch, tid, spawns[0].workspace, kind="worker_budget")

        second = kbd.dispatch_once(conn, spawn_fn=fake, failure_limit=DEFAULT_FAILURE_LIMIT)
        assert [t for t, *_ in second.spawned] == [tid]
        task = kb.get_task(conn, tid)

    assert len(spawns) == 2
    assert spawns[0].workspace == spawns[1].workspace == str(worktree)
    assert task.workspace_path == str(worktree)
    # Existing uncommitted diff survived the checkpoint and was not reset or re-created.
    assert (worktree / "README.md").read_text(encoding="utf-8") == "seed\nworker edit\n"
    assert (worktree / "module.py").read_text(encoding="utf-8") == "print('wip')\n"
    assert _git(worktree, git_env, "rev-parse", "--abbrev-ref", "HEAD") == branch
    status = {line.strip() for line in _git(worktree, git_env, "status", "--porcelain").splitlines()}
    assert {"M README.md", "?? module.py"} <= status
    # No second worktree was materialized for the resumed attempt.
    assert [p.resolve() for p in (repo / ".worktrees").iterdir()] == [worktree]
