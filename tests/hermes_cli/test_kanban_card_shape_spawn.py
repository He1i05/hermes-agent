"""Card-shape spawn failures: fall back deterministically, then ask a human.

Incident (Defect 2 of t_8781e723): a decomposed card was created with
``workspace_kind=worktree`` and no ``workspace_path`` while board ``default``
had no ``default_workdir``. Dispatch could not resolve a workspace, recorded
``spawn_failed`` twice and then ``gave_up {failures: 2}`` — a card that never
ran and never asked anyone.

The rules under test:

- a worktree card with no path uses the board's ``default_workdir`` and the
  fallback is recorded on the card (which board, which path), not silent;
- a workspace shape dispatch cannot resolve is NOT infrastructure: the card
  goes ``blocked``/``needs_input`` with the resolver's remedy as the reason and
  the retry budget is untouched, so it can never reach ``gave_up``;
- the normal worktree spawn path is unchanged.

Every repo is a throwaway under ``tmp_path``; the live checkout is never touched.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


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


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True, text=True)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")
    return repo


def _spawn_recorder():
    spawns: list[str] = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 4242

    return spawns, fake_spawn


def _events(conn, tid: str, kind: str):
    return [e for e in kb.list_events(conn, tid) if e.kind == kind]


def test_worktree_without_path_uses_board_default_workdir(
    kanban_home, all_assignees_spawnable, tmp_path: Path,
) -> None:
    """The board anchor resolves the card AND the fallback is on the card."""
    repo = _repo(tmp_path)
    kb.write_board_metadata("default", default_workdir=str(repo))
    spawns, fake_spawn = _spawn_recorder()

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="patch the repo", assignee="alice", workspace_kind="worktree")
        # The incident row: ``create_task`` stamps the board default at creation,
        # but a decomposer/legacy insert leaves workspace_path NULL. Null it so
        # the dispatcher itself has to resolve the board anchor.
        conn.execute("UPDATE tasks SET workspace_path = NULL WHERE id = ?", (tid,))
        conn.commit()
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == [tid], "a worktree card must spawn from the board default_workdir"
    assert res.card_shape_blocked == []

    expected = (repo / ".worktrees" / tid).resolve()
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None
        assert Path(task.workspace_path).resolve() == expected
        assert task.branch_name == f"wt/{tid}"
        assert task.status == "running"
        assert expected.is_dir()

        fallback = _events(conn, tid, "workspace_default_workdir_fallback")
        assert len(fallback) == 1, "the board fallback must be recorded, not silent"
        payload = fallback[0].payload
        assert payload["board"] == "default"
        assert payload["default_workdir"] == str(repo)
        assert Path(payload["workspace"]).resolve() == expected


def test_missing_path_and_no_default_workdir_blocks_with_remedy_not_gave_up(
    kanban_home, all_assignees_spawnable,
) -> None:
    """Card-shape errors park the card and spend no retry budget."""
    spawns, fake_spawn = _spawn_recorder()

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="bare worktree", assignee="alice", workspace_kind="worktree")
        # failure_limit=1: the old path tripped gave_up on the FIRST spawn
        # failure, so this proves the budget is not consumed at all.
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn, failure_limit=1)

    assert spawns == [], "an unresolvable workspace must never spawn a worker"
    assert [row[0] for row in res.card_shape_blocked] == [tid]
    assert tid not in res.auto_blocked, "a card-shape error is not the breaker's business"

    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None
        assert (task.status, task.block_kind) == ("blocked", "needs_input")
        assert task.consecutive_failures == 0, "no retry budget may be spent on a card shape"

        blocked = _events(conn, tid, "blocked")
        assert blocked, "the sticky needs_input block must be visible on the card"
        reason = blocked[-1].payload["reason"]
        assert "workspace_kind=worktree but no workspace_path" in reason
        assert "no default_workdir set" in reason
        assert "Set a board default workdir" in reason, "the remedy must be in the reason"

        assert _events(conn, tid, "gave_up") == [], "a card that never ran must never gave_up"

        runs = conn.execute(
            "SELECT outcome, status, error, metadata FROM task_runs WHERE task_id = ? ORDER BY id",
            (tid,),
        ).fetchall()
        spawn_runs = [r for r in runs if r["outcome"] == "spawn_failed"]
        assert len(spawn_runs) == 1, "the spawn attempt is closed as spawn_failed"
        assert "no default_workdir" in (spawn_runs[0]["error"] or "")
        metadata = spawn_runs[0]["metadata"] or ""
        assert '"card_shape": true' in metadata
        assert '"infrastructure"' not in metadata, "a card shape is not a host failure"


def test_normal_worktree_spawn_path_is_unchanged(
    kanban_home, all_assignees_spawnable, tmp_path: Path,
) -> None:
    """An anchored worktree card spawns as before, with no fallback event."""
    repo = _repo(tmp_path)
    spawns, fake_spawn = _spawn_recorder()

    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="patch the repo", assignee="alice",
            workspace_kind="worktree", workspace_path=str(repo),
        )
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == [tid]
    assert res.card_shape_blocked == []
    expected = (repo / ".worktrees" / tid).resolve()
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None
        assert Path(task.workspace_path).resolve() == expected
        assert task.branch_name == f"wt/{tid}"
        assert task.status == "running"
        assert _events(conn, tid, "workspace_default_workdir_fallback") == []


def test_non_absolute_worktree_path_blocks_instead_of_burning_budget(
    kanban_home, all_assignees_spawnable,
) -> None:
    """Every card-shape error follows the same park-and-ask path."""
    spawns, fake_spawn = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="relative worktree", assignee="alice",
            workspace_kind="worktree", workspace_path="relative/repo",
        )
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn, failure_limit=1)

    assert spawns == []
    assert [row[0] for row in res.card_shape_blocked] == [tid]
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None
        assert (task.status, task.block_kind) == ("blocked", "needs_input")
        assert task.consecutive_failures == 0
        reason = _events(conn, tid, "blocked")[-1].payload["reason"]
        assert "non-absolute worktree path" in reason
        assert "use an absolute path" in reason
        assert _events(conn, tid, "gave_up") == []
