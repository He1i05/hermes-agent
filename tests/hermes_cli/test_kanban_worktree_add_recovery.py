"""Recovery from a failed/timed-out ``git worktree add`` in kanban workspace resolution.

``git worktree add`` is not transactional: killed mid-checkout (the old hardcoded 60s timeout on
a ~28.4k-file repo) it leaves a partial tree, an admin entry still locked ``initializing``, a
half-written index (every tracked file reads as deleted) and the newly created branch. These
tests pin the sweep, the re-raise, the branch-preservation rule and the reuse guard that keeps
such a tree away from a worker.
"""

from __future__ import annotations

import subprocess
import types
from pathlib import Path

import pytest

from hermes_cli import kanban_db_workspace as kbw


def _git(*args: str, cwd: Path | str | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, f"git {' '.join(args)} failed: {result.stderr}"
    return result.stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    _git("init", "-q", str(project))
    _git("-C", str(project), "config", "user.email", "t@example.com")
    _git("-C", str(project), "config", "user.name", "t")
    (project / "README.md").write_text("hello\n", encoding="utf-8")
    (project / "sub").mkdir()
    (project / "sub" / "file.txt").write_text("data\n", encoding="utf-8")
    _git("-C", str(project), "add", "-A")
    _git("-C", str(project), "commit", "-q", "-m", "init")
    return project


def _branch_exists(repo: Path, branch: str) -> bool:
    return bool(_git("-C", str(repo), "branch", "--list", branch).strip())


def _poison_worktree(
    admin: Path, target: Path, lock_reason: str = "initializing"
) -> None:
    """Turn a healthy admin entry into the leftovers of an interrupted ``worktree add``.

    The index is emptied the way a killed checkout leaves it (valid, zero entries: every tracked
    file reads as deleted), and the admin entry stays locked ``initializing``.
    """
    result = subprocess.run(
        ["git", f"--git-dir={admin}", f"--work-tree={target}", "read-tree", "--empty"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    (admin / "locked").write_text(lock_reason + "\n", encoding="utf-8")


def _simulate_killed_add(
    repo: Path, target: Path, branch: str, *, create_branch: bool
) -> Path:
    """Write the on-disk leftovers ``git worktree add`` leaves behind when killed mid-checkout."""
    admin = repo / ".git" / "worktrees" / target.name
    admin.mkdir(parents=True)
    (admin / "gitdir").write_text(str(target / ".git") + "\n", encoding="utf-8")
    (admin / "commondir").write_text("../..\n", encoding="utf-8")
    (admin / "HEAD").write_text(f"ref: refs/heads/{branch}\n", encoding="utf-8")
    target.mkdir(parents=True, exist_ok=True)
    (target / ".git").write_text(f"gitdir: {admin}\n", encoding="utf-8")
    (target / "README.md").write_text("half-written\n", encoding="utf-8")
    (admin / "logs").mkdir()
    (admin / "ORIG_HEAD").write_text(
        _git("-C", str(repo), "rev-parse", "HEAD"), encoding="utf-8"
    )
    (admin / "COMMIT_EDITMSG").write_text("init\n", encoding="utf-8")
    _poison_worktree(admin, target)
    if create_branch:
        _git("-C", str(repo), "branch", branch, "HEAD")
    return admin


@pytest.fixture
def add_failure(monkeypatch: pytest.MonkeyPatch):
    """``kbw._git`` whose ``worktree add`` leaves a partial checkout behind, then fails."""
    real_git = kbw._git
    mode = {"value": "timeout", "calls": []}

    def fake_git(
        repo_root: Path, *args: str, timeout: int
    ) -> subprocess.CompletedProcess:
        mode["calls"].append(args)
        if args[:2] == ("worktree", "add"):
            if args[2] == "-b":
                branch, target = args[3], Path(args[4])
            else:
                target, branch = Path(args[2]), args[3]
            if mode["value"] != "nonzero_no_leftovers":
                _simulate_killed_add(repo_root, target, branch, create_branch="-b" in args)
            if mode["value"] == "timeout":
                raise subprocess.TimeoutExpired(cmd=["git", *args], timeout=timeout)
            return subprocess.CompletedProcess(
                ["git", *args], 128, "", f"fatal: '{target}' already exists"
            )
        return real_git(repo_root, *args, timeout=timeout)

    monkeypatch.setattr(kbw, "_git", fake_git)
    return mode


# ---------------------------------------------------------------------------
# Timeout / non-zero exit mid-add: sweep the leftovers, then re-raise
# ---------------------------------------------------------------------------


def test_add_timeout_sweeps_leftovers_and_reraises(repo: Path, add_failure) -> None:
    """A killed add must not leave the partial tree, admin entry or brand-new branch behind."""
    target = repo / ".worktrees" / "t_timeout1"
    admin = repo / ".git" / "worktrees" / "t_timeout1"
    with pytest.raises(subprocess.TimeoutExpired):
        kbw._ensure_git_worktree(repo, target, "wt/t_timeout1")
    assert not target.exists()
    assert not admin.exists()
    assert not _branch_exists(repo, "wt/t_timeout1")
    # The dispatcher still sees the failure (spawn_failed), and the repo itself is intact.
    assert (repo / "README.md").read_text(encoding="utf-8") == "hello\n"


def test_add_nonzero_exit_sweeps_leftovers_and_raises_runtime_error(
    repo: Path, add_failure
) -> None:
    target = repo / ".worktrees" / "t_failed1"
    admin = repo / ".git" / "worktrees" / "t_failed1"
    add_failure["value"] = "nonzero"
    with pytest.raises(RuntimeError, match="git worktree add failed"):
        kbw._ensure_git_worktree(repo, target, "wt/t_failed1")
    assert not target.exists()
    assert not admin.exists()
    assert not _branch_exists(repo, "wt/t_failed1")


def test_add_failure_keeps_a_preexisting_branch(repo: Path, add_failure) -> None:
    """Cleanup may only delete the branch this call created — never one that already existed."""
    _git("-C", str(repo), "branch", "wt/t_keepbranch", "HEAD")
    target = repo / ".worktrees" / "t_keepbranch"
    with pytest.raises(subprocess.TimeoutExpired):
        kbw._ensure_git_worktree(repo, target, "wt/t_keepbranch")
    assert not target.exists()
    assert _branch_exists(repo, "wt/t_keepbranch")  # pre-existing branch survives
    # And the retry now reuses that branch instead of forcing it again.
    assert any(
        args[:2] == ("worktree", "add") and "-b" not in args
        for args in add_failure["calls"]
    ), add_failure["calls"]


def test_inconclusive_branch_probe_never_deletes_the_branch(repo: Path, monkeypatch) -> None:
    """A failed ``show-ref`` answers nothing about the branch, so the sweep must keep it.

    Reading "unknown" as "absent" would make the sweep delete a branch that already carried
    work. The ``-b`` path is still taken (the add then fails loudly), but nothing is deleted.
    """
    _git("-C", str(repo), "branch", "wt/t_unknown", "HEAD")
    tip = _git("-C", str(repo), "rev-parse", "wt/t_unknown").strip()
    real_git = kbw._git

    def fake_git(repo_root: Path, *args: str, timeout: int):
        if args[:2] == ("rev-parse", "--verify"):
            raise subprocess.TimeoutExpired(cmd=["git", *args], timeout=timeout)
        if args[:2] == ("worktree", "add"):
            target = Path(args[4]) if args[2] == "-b" else Path(args[2])
            # The branch already exists, so the add creates no ref of its own before failing.
            _simulate_killed_add(repo_root, target, "wt/t_unknown", create_branch=False)
            return subprocess.CompletedProcess(
                ["git", *args], 128, "", "fatal: a branch named 'wt/t_unknown' already exists"
            )
        return real_git(repo_root, *args, timeout=timeout)

    monkeypatch.setattr(kbw, "_git", fake_git)
    target = repo / ".worktrees" / "t_unknown"
    with pytest.raises(RuntimeError, match="worktree add failed"):
        kbw._ensure_git_worktree(repo, target, "wt/t_unknown")

    assert not target.exists()  # this repo's own half-written checkout is still swept
    assert _git("-C", str(repo), "rev-parse", "wt/t_unknown").strip() == tip


def test_add_failure_keeps_a_directory_it_did_not_create(repo: Path, add_failure, tmp_path: Path) -> None:
    """A path that predates the add is not ours to delete: git wrote nothing there.

    A caller-named ``workspace_path`` can hold another repo's checkout (its common dir differs,
    so the reuse guard does not answer it). ``worktree add`` then fails with "already exists" and
    the sweep must leave the files — and the other repository — untouched.
    """
    other = tmp_path / "other-repo"
    other.mkdir()
    _git("init", "-q", str(other))
    _git("-C", str(other), "config", "user.email", "t@example.com")
    _git("-C", str(other), "config", "user.name", "t")
    (other / "mine.txt").write_text("someone else's work\n", encoding="utf-8")
    _git("-C", str(other), "add", "-A")
    _git("-C", str(other), "commit", "-q", "-m", "other")

    add_failure["value"] = "nonzero_no_leftovers"
    with pytest.raises(RuntimeError, match="already exists"):
        kbw._ensure_git_worktree(repo, other, "wt/t_occupied")

    assert (other / "mine.txt").read_text(encoding="utf-8") == "someone else's work\n"
    assert not _branch_exists(repo, "wt/t_occupied")  # nothing was created, nothing to delete


# ---------------------------------------------------------------------------
# Reuse guard: an ``initializing``-locked tree is never handed out as ready
# ---------------------------------------------------------------------------


def test_reuse_rebuilds_a_tree_locked_initializing(repo: Path) -> None:
    """A pre-fix timeout / SIGKILL leftover reads as a valid worktree; it must be rebuilt."""
    target = repo / ".worktrees" / "t_poison1"
    kbw._ensure_git_worktree(repo, target, "wt/t_poison1")
    admin = repo / ".git" / "worktrees" / "t_poison1"
    _poison_worktree(admin, target)
    # The poison really is poisonous: the emptied index stages every tracked file as deleted.
    assert "D  README.md" in _git("-C", str(target), "status", "--porcelain")

    kbw._ensure_git_worktree(repo, target, "wt/t_poison1")

    assert not admin.exists() or not (admin / "locked").exists()
    assert _git("-C", str(target), "status", "--porcelain").strip() == ""
    assert (target / "README.md").read_text(encoding="utf-8") == "hello\n"
    assert (
        _git("-C", str(target), "rev-parse", "--abbrev-ref", "HEAD").strip()
        == "wt/t_poison1"
    )
    assert _branch_exists(repo, "wt/t_poison1")  # the branch is preserved, not deleted


def test_reuse_accepts_healthy_and_legitimately_locked_worktrees(
    repo: Path, monkeypatch
) -> None:
    """Only ``initializing`` is poison — a clean tree, or one locked for another reason, is reused."""
    target = repo / ".worktrees" / "t_healthy1"
    kbw._ensure_git_worktree(repo, target, "wt/t_healthy1")
    _git(
        "-C",
        str(repo),
        "worktree",
        "lock",
        "--reason",
        "in use by a session",
        str(target),
    )

    calls: list[tuple[str, ...]] = []
    real_git = kbw._git

    def recording_git(repo_root: Path, *args: str, timeout: int):
        calls.append(args)
        return real_git(repo_root, *args, timeout=timeout)

    monkeypatch.setattr(kbw, "_git", recording_git)
    kbw._ensure_git_worktree(repo, target, "wt/t_healthy1")

    assert not [args for args in calls if args[:2] == ("worktree", "add")]
    assert (repo / ".git" / "worktrees" / "t_healthy1" / "locked").read_text(
        encoding="utf-8"
    ).strip() == ("in use by a session")


def test_resolve_named_path_rebuilds_a_tree_locked_initializing(repo: Path) -> None:
    """The caller-named ``workspace_path`` reuse path is guarded by the same rule."""
    named = repo / ".worktrees" / "t_named01"
    kbw._ensure_git_worktree(repo, named, "wt/t_named01")
    _poison_worktree(repo / ".git" / "worktrees" / "t_named01", named)
    task = types.SimpleNamespace(
        id="t_named01", branch_name="wt/t_named01", workspace_path=str(named)
    )

    path, branch = kbw._resolve_worktree_workspace(task)

    assert (path, branch) == (named, "wt/t_named01")
    assert _git("-C", str(named), "status", "--porcelain").strip() == ""
    assert (named / "README.md").read_text(encoding="utf-8") == "hello\n"


def test_add_timeout_is_long_enough_for_a_real_checkout() -> None:
    """Regression pin: the ~28.4k-file hermes-agent checkout needs minutes, not 60s."""
    assert kbw._WORKTREE_ADD_TIMEOUT >= 240
