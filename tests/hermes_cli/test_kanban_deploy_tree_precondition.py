"""Pre-dispatch deploy-tree assertion (``hermes_cli.kanban_db_deploy_tree``).

The deploy checkout — ``<hermes-home>/hermes-agent`` — is the tree systemd runs:
every newly spawned worker, every ``hermes`` CLI call and every no-agent cron
script imports it from disk. On 2026-11-10 a card body said "create a feature
branch from the deploy tree … commit there" and the worker ran ``git checkout
-b`` in that tree, serving unreviewed WIP to the live install for ~30 minutes.

The guard under test refuses to spawn a *repo-touching* card while that checkout
is off-lane or dirty, names the reason in
``deploy_tree_guard.py``'s vocabulary, and books the run ``spawn_failed`` /
``infrastructure`` (no retry budget spent). A persistent tree state parks the card
``needs_input``; a transient probe failure (timeout, exec failure, a lock) is
retried on a bounded backoff ladder and returns the card to its source phase for
a spaced retry — it must never become a human gate.
Scope is not global: only worktree cards anchored inside the checkout and cards
whose body *names* it are asserted, so a dirty update-day cannot wedge the board.

Every git probe runs against a tmp repo; the live checkout is never touched.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_deploy_tree as dt
from hermes_cli import kanban_db_dispatch as kbd


# ---------------------------------------------------------------------------
# Fixtures: isolated board home + a throwaway deploy checkout
# ---------------------------------------------------------------------------


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git", "-C", str(cwd),
            "-c", "user.name=Test User",
            "-c", "user.email=test@example.com",
            "-c", "commit.gpgsign=false",
            *args,
        ],
        check=True, capture_output=True, text=True,
    ).stdout


@pytest.fixture
def deploy_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A tmp git repo standing in for the deploy checkout, on the carry lane."""
    repo = tmp_path / "deploy" / "hermes-agent"
    repo.mkdir(parents=True)
    subprocess.run(
        ["git", "init", "-b", "carry/v0.23.0-main", str(repo)],
        check=True, capture_output=True, text=True,
    )
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")
    monkeypatch.setenv(dt.DEPLOY_ROOT_ENV, str(repo))
    monkeypatch.delenv(dt.ALLOW_OFFLANE_ENV, raising=False)
    return repo


class _Task:
    """Minimal stand-in for ``kanban_db.Task`` on the pure-helper tests."""

    def __init__(self, *, body: str | None = None, workspace_kind: str = "scratch",
                 workspace_path: str | None = None):
        self.body = body
        self.workspace_kind = workspace_kind
        self.workspace_path = workspace_path


def _off_lane(repo: Path) -> None:
    _git(repo, "checkout", "-b", "feature/off-lane")


def _head8(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").strip()[:8]


# ---------------------------------------------------------------------------
# AC1 — the pure precondition: None on a clean lane, two named reasons
# ---------------------------------------------------------------------------


def test_clean_lane_returns_none(deploy_repo: Path) -> None:
    task = _Task(body=f"work in `{deploy_repo}` please")
    assert dt.deploy_tree_precondition(task, "/tmp/elsewhere") is None


def test_off_lane_branch_returns_named_reason(deploy_repo: Path) -> None:
    _off_lane(deploy_repo)
    task = _Task(body=f"commit into `{deploy_repo}`")
    reason = dt.deploy_tree_precondition(task, "/tmp/elsewhere")
    assert reason == f"deploy-tree-off-lane branch=feature/off-lane head={_head8(deploy_repo)}"


def test_dirty_tree_returns_named_reason(deploy_repo: Path) -> None:
    (deploy_repo / "README.md").write_text("modified\n", encoding="utf-8")
    (deploy_repo / "untracked.py").write_text("x = 1\n", encoding="utf-8")
    task = _Task(body=f"commit into `{deploy_repo}`")
    assert dt.deploy_tree_precondition(task, "/tmp/elsewhere") == "deploy-tree-dirty files=2"


def test_main_lane_is_accepted(deploy_repo: Path) -> None:
    _git(deploy_repo, "checkout", "-b", "main")
    task = _Task(body=f"commit into `{deploy_repo}`")
    assert dt.deploy_tree_precondition(task, "/tmp/elsewhere") is None


def test_unreadable_root_is_inert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(dt.DEPLOY_ROOT_ENV, str(tmp_path / "not-a-repo"))
    task = _Task(body=f"commit into `{tmp_path / 'not-a-repo'}`")
    assert dt.deploy_tree_precondition(task, "/tmp/elsewhere") is None


# ---------------------------------------------------------------------------
# Scope — which cards are asserted (not global, and normalised body matching)
# ---------------------------------------------------------------------------


def test_card_not_naming_the_tree_is_out_of_scope(deploy_repo: Path) -> None:
    _off_lane(deploy_repo)
    task = _Task(body="fix the parser cache in an unrelated repo")
    assert dt.deploy_tree_precondition(task, "/tmp/elsewhere") is None


def test_dirty_tree_does_not_touch_other_worktrees(deploy_repo: Path) -> None:
    (deploy_repo / "untracked.py").write_text("x = 1\n", encoding="utf-8")
    task = _Task(workspace_kind="worktree", workspace_path="/tmp/other-repo")
    assert dt.deploy_tree_precondition(task, "/tmp/other-repo/.worktrees/x") is None


def test_worktree_workspace_inside_the_checkout_is_in_scope(deploy_repo: Path) -> None:
    _off_lane(deploy_repo)
    workspace = deploy_repo / ".worktrees" / "t_1"
    task = _Task(workspace_kind="worktree", workspace_path=str(deploy_repo))
    task.body = None
    assert dt.deploy_tree_precondition(task, str(workspace)) is not None


def test_tilde_form_of_the_path_is_in_scope(deploy_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _off_lane(deploy_repo)
    # ``deploy_repo`` is <tmp>/deploy/hermes-agent; make "~/hermes-agent" its tilde form.
    monkeypatch.setattr(Path, "home", lambda: deploy_repo.parent)
    task = _Task(body="branch from `~/hermes-agent` and commit there")
    reason = dt.deploy_tree_precondition(task, "/tmp/elsewhere")
    assert reason is not None and reason.startswith("deploy-tree-off-lane")


def test_home_variable_form_of_the_path_is_in_scope(
    deploy_repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _off_lane(deploy_repo)
    monkeypatch.setenv("HOME", str(deploy_repo.parent))
    task = _Task(body="branch from `$HOME/hermes-agent` and commit there")
    reason = dt.deploy_tree_precondition(task, "/tmp/elsewhere")
    assert reason is not None and reason.startswith("deploy-tree-off-lane")


# ---------------------------------------------------------------------------
# AC2/AC3/AC4 — the dispatcher seam
# ---------------------------------------------------------------------------


def _spawn_recorder():
    spawns: list[str] = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 4242

    return spawns, fake_spawn


def test_naming_card_is_refused_and_blocked_needs_input(
    kanban_home, deploy_repo: Path, all_assignees_spawnable,
) -> None:
    _off_lane(deploy_repo)
    spawns, fake_spawn = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="repo card", assignee="alice",
            body=f"create a branch in `{deploy_repo}` and commit there",
        )
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == [], "a repo-touching card must not spawn while the tree is off-lane"
    assert [row[0] for row in res.deploy_tree_refused] == [tid]
    assert res.deploy_tree_refused[0][1].startswith("deploy-tree-off-lane branch=feature/off-lane")

    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert (task.status, task.block_kind) == ("blocked", "needs_input")

        blocked = [e for e in kb.list_events(conn, tid) if e.kind == "blocked"]
        assert blocked, "the sticky needs_input block must be visible on the card"
        reason = blocked[-1].payload["reason"]
        assert reason.startswith("deploy-tree-off-lane branch=feature/off-lane")
        assert "restore the deploy checkout" in reason

        runs = conn.execute(
            "SELECT outcome, status, error, metadata FROM task_runs WHERE task_id = ? "
            "ORDER BY id", (tid,),
        ).fetchall()
        spawn_runs = [r for r in runs if r["outcome"] == "spawn_failed"]
        assert len(spawn_runs) == 1, "the spawn attempt is closed as spawn_failed"
        assert "deploy-tree-off-lane" in (spawn_runs[0]["error"] or "")
        assert '"infrastructure": true' in (spawn_runs[0]["metadata"] or "")

        # The cause is the host's tree, not the card: no retry budget is spent.
        assert task.consecutive_failures == 0
        # Sticky block is the terminal state, not a crash/auto-block.
        assert tid not in res.auto_blocked


def test_non_naming_card_still_spawns(deploy_repo: Path, kanban_home, all_assignees_spawnable) -> None:
    _off_lane(deploy_repo)
    spawns, fake_spawn = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="unrelated", assignee="alice", body="fix a parser bug")
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == [tid], "scope is not global: unrelated cards must keep dispatching"
    assert res.deploy_tree_refused == []


def test_worktree_card_anchored_on_the_checkout_is_refused(
    deploy_repo: Path, kanban_home, all_assignees_spawnable,
) -> None:
    _off_lane(deploy_repo)
    spawns, fake_spawn = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="repo worktree card", assignee="alice", body="implement the thing",
            workspace_kind="worktree", workspace_path=str(deploy_repo),
        )
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == []
    assert [row[0] for row in res.deploy_tree_refused] == [tid]


def test_escape_hatch_spawns_and_logs_the_bypass(
    deploy_repo: Path, kanban_home, all_assignees_spawnable, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _off_lane(deploy_repo)
    monkeypatch.setenv(dt.ALLOW_OFFLANE_ENV, "1")
    spawns, fake_spawn = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="repair the tree", assignee="alice",
            body=f"restore `{deploy_repo}` to the carry lane",
        )
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == [tid], "the escape hatch must let a repair card spawn while off-lane"
    assert res.deploy_tree_refused == []

    with kbc.connect() as conn:
        events = [e for e in kb.list_events(conn, tid) if e.kind == "deploy_tree_bypassed"]
        assert len(events) == 1
        payload = events[0].payload
        assert payload["root"] == str(deploy_repo.resolve())
        assert payload["via"] == f"{dt.ALLOW_OFFLANE_ENV}=1"
        # The event names the refusal it overrode — a bypass is never a mystery.
        assert payload["reason"].startswith("deploy-tree-off-lane branch=feature/off-lane")


def test_escape_hatch_does_not_log_for_out_of_scope_cards(
    deploy_repo: Path, kanban_home, all_assignees_spawnable, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(dt.ALLOW_OFFLANE_ENV, "1")
    spawns, fake_spawn = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="unrelated", assignee="alice", body="parser bug")
        kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == [tid]
    with kbc.connect() as conn:
        assert not [e for e in kb.list_events(conn, tid) if e.kind == "deploy_tree_bypassed"]


def test_review_lane_card_is_refused_and_blocked_too(
    deploy_repo: Path, kanban_home, all_assignees_spawnable, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reviewer run ends in the ``review`` phase, not ``ready``; the sticky
    block must land for that lane as well."""
    import hermes_cli.config as cfgmod

    _off_lane(deploy_repo)
    monkeypatch.setattr(
        cfgmod, "load_config", lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )
    spawns, fake_spawn = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="review the branch", assignee="reviewer",
            body=f"review the change committed in `{deploy_repo}`",
        )
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        assert kb.request_review(
            conn, tid, summary="PR ready", expected_run_id=claimed.current_run_id,
        )
        assert kb.get_task(conn, tid).status == "review"
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == []
    assert [row[0] for row in res.deploy_tree_refused] == [tid]
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert (task.status, task.block_kind) == ("blocked", "needs_input")


# ---------------------------------------------------------------------------
# Transient vs persistent classification (defect: a slow probe became a gate)
# ---------------------------------------------------------------------------


def _timeout_git(argv, **kwargs):
    raise subprocess.TimeoutExpired(cmd=argv, timeout=dt._GIT_TIMEOUT_SECONDS)


def test_clean_lane_assessment_is_success_with_probe_evidence(deploy_repo: Path) -> None:
    assessment = dt.deploy_tree_assessment(
        _Task(body=f"work in `{deploy_repo}`"), "/tmp/elsewhere",
    )
    assert assessment is not None
    assert assessment.reason is None
    assert assessment.transient is False
    assert assessment.exit_code == 0
    assert assessment.probe == "status"


def test_timeout_is_retried_on_the_backoff_ladder_then_transient(
    deploy_repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    calls: list[list[str]] = []

    def fake_git(argv, **kwargs):
        calls.append(argv)
        raise subprocess.TimeoutExpired(cmd=argv, timeout=dt._GIT_TIMEOUT_SECONDS)

    monkeypatch.setattr(dt, "_run_git", fake_git)
    monkeypatch.setattr(dt, "_sleep", sleeps.append)

    assessment = dt.deploy_tree_assessment(
        _Task(body=f"work in `{deploy_repo}`"), "/tmp/elsewhere",
    )

    assert assessment is not None
    assert assessment.transient is True
    assert assessment.reason.startswith("deploy-tree-unreadable root=")
    assert "attempts=3" in assessment.reason
    assert assessment.probe == "is-inside-work-tree"
    assert assessment.attempts == dt._PROBE_ATTEMPTS == 3
    assert assessment.exit_code is None
    assert "TimeoutExpired" in assessment.stderr
    assert len(calls) == 3, "a transient probe is retried, not decided on the first stall"
    assert sleeps == [0.5, 1.0], "bounded backoff ladder, no sleep after the last attempt"


def test_status_lock_is_retried_then_transient_with_exit_code_and_stderr(
    deploy_repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_git = dt._run_git
    sleeps: list[float] = []

    def fake_git(argv, **kwargs):
        if argv[3:4] == ["status"]:
            return subprocess.CompletedProcess(
                argv, 128, "",
                "fatal: Unable to create '.git/index.lock': File exists.\n",
            )
        return real_git(argv, **kwargs)

    monkeypatch.setattr(dt, "_run_git", fake_git)
    monkeypatch.setattr(dt, "_sleep", sleeps.append)

    assessment = dt.deploy_tree_assessment(
        _Task(body=f"work in `{deploy_repo}`"), "/tmp/elsewhere",
    )

    assert assessment is not None
    assert assessment.transient is True, "a status run that cannot read the index proves nothing"
    assert assessment.probe == "status"
    assert assessment.attempts == 3
    assert assessment.exit_code == 128
    assert "index.lock" in assessment.stderr
    assert sleeps == [0.5, 1.0]
    payload = assessment.event_payload()
    assert payload["probe_exit_code"] == 128
    assert "index.lock" in payload["probe_stderr"]
    assert payload["probe_attempts"] == 3
    assert payload["transient"] is True


def test_non_git_directory_is_a_persistent_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "deploy" / "hermes-agent"
    repo.mkdir(parents=True)  # an existing dir that is not a git worktree
    monkeypatch.setenv(dt.DEPLOY_ROOT_ENV, str(repo))

    assessment = dt.deploy_tree_assessment(
        _Task(body=f"commit into `{repo}`"), "/tmp/elsewhere",
    )

    assert assessment is not None
    assert assessment.transient is False, "an unreadable dir is a tree state, not a stall"
    assert assessment.reason == f"deploy-tree-not-a-repo root={repo.resolve()}"
    assert assessment.probe == "is-inside-work-tree"
    assert assessment.exit_code not in (None, 0)
    assert "not a git repository" in assessment.stderr


def test_off_lane_assessment_is_persistent(deploy_repo: Path) -> None:
    _off_lane(deploy_repo)
    assessment = dt.deploy_tree_assessment(
        _Task(body=f"commit into `{deploy_repo}`"), "/tmp/elsewhere",
    )
    assert assessment is not None
    assert assessment.transient is False
    assert assessment.reason == (
        f"deploy-tree-off-lane branch=feature/off-lane head={_head8(deploy_repo)}"
    )
    assert assessment.attempts == 1


def test_dirty_assessment_is_persistent(deploy_repo: Path) -> None:
    (deploy_repo / "README.md").write_text("modified\n", encoding="utf-8")
    assessment = dt.deploy_tree_assessment(
        _Task(body=f"commit into `{deploy_repo}`"), "/tmp/elsewhere",
    )
    assert assessment is not None
    assert assessment.transient is False
    assert assessment.reason == "deploy-tree-dirty files=1"
    assert assessment.probe == "status"


def test_transient_timeout_is_retried_and_never_blocks_needs_input(
    kanban_home, deploy_repo: Path, all_assignees_spawnable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(dt, "_run_git", _timeout_git)
    monkeypatch.setattr(dt, "_sleep", sleeps.append)

    spawns, fake_spawn = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="repo card", assignee="alice",
            body=f"create a branch in `{deploy_repo}` and commit there",
        )
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == []
    assert [row[0] for row in res.deploy_tree_refused] == [tid]
    assert res.deploy_tree_refused[0][1].startswith("deploy-tree-unreadable root=")

    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert task.status == "ready", "an exhausted transient probe is retried, not parked"
        assert task.block_kind is None
        assert task.consecutive_failures == 0
        assert sleeps == [0.5, 1.0]

        events = kb.list_events(conn, tid)
        assert not [e for e in events if e.kind == "blocked"], (
            "a spawn-time probe failure must never map to needs_input"
        )
        refused = [e for e in events if e.kind == "deploy_tree_refused"]
        assert refused, "the probe evidence must be on the card, not discarded"
        payload = refused[-1].payload
        assert payload["transient"] is True
        assert payload["probe"] == "is-inside-work-tree"
        assert payload["probe_attempts"] == 3
        assert payload["probe_exit_code"] is None
        assert "TimeoutExpired" in payload["probe_stderr"]

        runs = conn.execute(
            "SELECT outcome, status, error, metadata FROM task_runs WHERE task_id = ? "
            "ORDER BY id", (tid,),
        ).fetchall()
        spawn_runs = [r for r in runs if r["outcome"] == "spawn_failed"]
        assert len(spawn_runs) == 1
        metadata = json.loads(spawn_runs[0]["metadata"])
        assert metadata["infrastructure"] is True
        assert metadata["retry_status"] == "ready"
        assert metadata["failures"] == 0
        assert metadata["probe_attempts"] == 3
        assert metadata["probe_exit_code"] is None
        assert "TimeoutExpired" in metadata["probe_stderr"]


def test_status_lock_dispatcher_retries_with_exit_code_on_the_event(
    kanban_home, deploy_repo: Path, all_assignees_spawnable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_git = dt._run_git

    def fake_git(argv, **kwargs):
        if argv[3:4] == ["status"]:
            return subprocess.CompletedProcess(
                argv, 128, "",
                "fatal: Unable to create '.git/index.lock': File exists.\n",
            )
        return real_git(argv, **kwargs)

    monkeypatch.setattr(dt, "_run_git", fake_git)
    monkeypatch.setattr(dt, "_sleep", lambda seconds: None)

    spawns, fake_spawn = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="repo card", assignee="alice",
            body=f"create a branch in `{deploy_repo}` and commit there",
        )
        kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == []
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert (task.status, task.block_kind) == ("ready", None)
        payload = [e for e in kb.list_events(conn, tid) if e.kind == "deploy_tree_refused"][-1].payload
        assert payload["probe"] == "status"
        assert payload["probe_attempts"] == 3
        assert payload["probe_exit_code"] == 128
        assert "index.lock" in payload["probe_stderr"]


def test_non_git_deploy_root_blocks_needs_input_with_distinct_reason(
    tmp_path: Path, kanban_home, monkeypatch: pytest.MonkeyPatch,
    all_assignees_spawnable,
) -> None:
    repo = tmp_path / "deploy" / "hermes-agent"
    repo.mkdir(parents=True)
    monkeypatch.setenv(dt.DEPLOY_ROOT_ENV, str(repo))

    spawns, fake_spawn = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="repo card", assignee="alice",
            body=f"commit into `{repo}` and push",
        )
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == []
    assert [row[0] for row in res.deploy_tree_refused] == [tid]
    assert res.deploy_tree_refused[0][1] == f"deploy-tree-not-a-repo root={repo.resolve()}"

    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert (task.status, task.block_kind) == ("blocked", "needs_input")
        blocked = [e for e in kb.list_events(conn, tid) if e.kind == "blocked"]
        assert blocked[-1].payload["reason"].startswith("deploy-tree-not-a-repo")
        refused = [e for e in kb.list_events(conn, tid) if e.kind == "deploy_tree_refused"]
        assert refused[-1].payload["transient"] is False
        assert refused[-1].payload["probe_exit_code"] not in (None, 0)


def test_identity_probe_failure_is_transient_not_a_gate(
    deploy_repo: Path, kanban_home, monkeypatch: pytest.MonkeyPatch,
    all_assignees_spawnable,
) -> None:
    """A ``rev-parse`` that keeps failing proves nothing about the lane.

    ``needs_input`` is reserved for a *named* tree state (not-a-repo, off-lane,
    dirty); an identity probe that cannot answer is retried and then booked
    infrastructure, exactly like a timeout.
    """
    real_git = dt._run_git

    def fake_git(argv, **kwargs):
        if argv[3:6] == ["rev-parse", "--abbrev-ref", "HEAD"]:
            return subprocess.CompletedProcess(
                argv, 128, "", "fatal: unable to read HEAD\n",
            )
        return real_git(argv, **kwargs)

    monkeypatch.setattr(dt, "_run_git", fake_git)
    monkeypatch.setattr(dt, "_sleep", lambda seconds: None)

    assessment = dt.deploy_tree_assessment(
        _Task(body=f"commit into `{deploy_repo}`"), "/tmp/elsewhere",
    )
    assert assessment is not None
    assert assessment.transient is True
    assert assessment.probe == "abbrev-ref"
    assert assessment.attempts == dt._PROBE_ATTEMPTS == 3
    assert assessment.exit_code == 128
    assert "unable to read HEAD" in assessment.stderr
    assert assessment.reason.startswith("deploy-tree-unreadable root=")

    spawns, fake_spawn = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="repo card", assignee="alice",
            body=f"create a branch in `{deploy_repo}` and commit there",
        )
        kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == []
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert (task.status, task.block_kind) == ("ready", None), (
            "no spawn-time probe failure may map to needs_input"
        )
        assert not [e for e in kb.list_events(conn, tid) if e.kind == "blocked"]
        payload = [
            e for e in kb.list_events(conn, tid) if e.kind == "deploy_tree_refused"
        ][-1].payload
        assert payload["probe"] == "abbrev-ref"
        assert payload["probe_exit_code"] == 128
        assert "unable to read HEAD" in payload["probe_stderr"]

