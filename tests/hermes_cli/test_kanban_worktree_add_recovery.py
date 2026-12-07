"""Recovery from a failed/timed-out ``git worktree add`` in kanban workspace resolution.

``git worktree add`` is not transactional: killed mid-checkout (the old hardcoded 60s timeout on
a ~28.4k-file repo) it leaves a partial tree, an admin entry still locked ``initializing``, a
half-written index (every tracked file reads as deleted) and the newly created branch. These
tests pin the sweep, the re-raise, the branch-preservation rule and the reuse guard that keeps
such a tree away from a worker.
"""

from __future__ import annotations

import subprocess
import threading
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
    # A killed add also strands the admin entry's own write lock (0 bytes, never committed).
    (admin / "index.lock").write_bytes(b"")
    if create_branch:
        _git("-C", str(repo), "branch", branch, "HEAD")
    return admin


def _add_argv(args: tuple[str, ...]) -> tuple[str, ...]:
    """The ``worktree add …`` tail of a recorded add argv (git ``-c`` flags may precede it)."""
    for index in range(len(args) - 1):
        if args[index:index + 2] == ("worktree", "add"):
            return args[index + 2:]
    return ()


@pytest.fixture
def add_failure(monkeypatch: pytest.MonkeyPatch):
    """``kbw._git`` whose ``worktree add`` leaves a partial checkout behind, then fails."""
    real_git = kbw._git
    mode = {"value": "timeout", "calls": []}

    def fake_git(
        repo_root: Path, *args: str, timeout: int, **kwargs
    ) -> subprocess.CompletedProcess:
        mode["calls"].append(args)
        add = _add_argv(args)
        if add:
            if add[0] == "-b":
                branch, target = add[1], Path(add[2])
            else:
                target, branch = Path(add[0]), add[1]
            if mode["value"] != "nonzero_no_leftovers":
                _simulate_killed_add(repo_root, target, branch, create_branch="-b" in add)
            if mode["value"] == "timeout":
                raise subprocess.TimeoutExpired(cmd=["git", *args], timeout=timeout)
            return subprocess.CompletedProcess(
                ["git", *args], 128, "", f"fatal: '{target}' already exists"
            )
        return real_git(repo_root, *args, timeout=timeout, **kwargs)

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
    # The kill also stranded the admin entry's write lock; the sweep must clear it too, or the
    # next `git add` in that tree fails on it and `worktree prune` never removes it.
    assert not list((repo / ".git" / "worktrees").glob("*/index.lock"))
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
        not _add_argv(args)[:1] == ("-b",) and _add_argv(args)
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

    def fake_git(repo_root: Path, *args: str, timeout: int, **kwargs):
        if args[:2] == ("rev-parse", "--verify"):
            raise subprocess.TimeoutExpired(cmd=["git", *args], timeout=timeout)
        add = _add_argv(args)
        if add:
            target = Path(add[2]) if add[0] == "-b" else Path(add[0])
            # The branch already exists, so the add creates no ref of its own before failing.
            _simulate_killed_add(repo_root, target, "wt/t_unknown", create_branch=False)
            return subprocess.CompletedProcess(
                ["git", *args], 128, "", "fatal: a branch named 'wt/t_unknown' already exists"
            )
        return real_git(repo_root, *args, timeout=timeout, **kwargs)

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

    def recording_git(repo_root: Path, *args: str, timeout: int, **kwargs):
        calls.append(args)
        return real_git(repo_root, *args, timeout=timeout, **kwargs)

    monkeypatch.setattr(kbw, "_git", recording_git)
    kbw._ensure_git_worktree(repo, target, "wt/t_healthy1")

    assert not [args for args in calls if _add_argv(args)]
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


# ---------------------------------------------------------------------------
# Serialized creation: one add at a time per repository, across processes
# ---------------------------------------------------------------------------


def test_concurrent_adds_do_not_overlap(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two concurrent adds on one repo must never run at the same time (per-repo slot).

    The dispatcher's lane loop is sequential but the systemd gateway, per-profile dispatchers and
    transient worker gateways all point at the same clone; unserialized they start several
    multi-hundred-MB checkouts in the same second and starve each other into the timeout that
    poisons trees.
    """
    real_git = kbw._git
    state = {"inside": 0, "peak": 0}
    lock = threading.Lock()
    peer_arrived = threading.Event()

    def gated_git(repo_root: Path, *args: str, timeout: int, **kwargs):
        if not _add_argv(args):
            return real_git(repo_root, *args, timeout=timeout, **kwargs)
        with lock:
            state["inside"] += 1
            state["peak"] = max(state["peak"], state["inside"])
            if state["inside"] > 1:
                peer_arrived.set()
        try:
            # Hold the critical section long enough for an unserialized peer to overlap. A
            # serialized peer cannot reach here until this call returns, so the wait times out.
            peer_arrived.wait(timeout=1.0)
            return real_git(repo_root, *args, timeout=timeout, **kwargs)
        finally:
            with lock:
                state["inside"] -= 1

    monkeypatch.setattr(kbw, "_git", gated_git)
    targets = [repo / ".worktrees" / f"t_conc{i}" for i in range(2)]
    threads = [
        threading.Thread(
            target=kbw._ensure_git_worktree, args=(repo, target, f"wt/{target.name}")
        )
        for target in targets
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=180)

    assert [thread.is_alive() for thread in threads] == [False, False]
    assert state["peak"] == 1, "worktree adds overlapped on one repository"
    for target in targets:
        assert _git("-C", str(target), "status", "--porcelain").strip() == ""
    assert len(list((repo / ".git" / "worktrees").glob("*/locked"))) == 0


# ---------------------------------------------------------------------------
# Index gate: an index-less checkout is never handed to a worker
# ---------------------------------------------------------------------------


def test_reuse_rebuilds_a_tree_whose_index_vanished(repo: Path) -> None:
    """The `locked` file is not the only poison: an unlocked, index-less tree must be rebuilt.

    A tree with no index reports every tracked file of HEAD as a staged deletion (28450 ``D`` on
    hermes-agent) — one ``git add -A`` from deleting the tree. Nothing about it looks broken to
    the old guard once ``locked`` is gone.
    """
    target = repo / ".worktrees" / "t_noidx1"
    kbw._ensure_git_worktree(repo, target, "wt/t_noidx1")
    admin = repo / ".git" / "worktrees" / "t_noidx1"
    (admin / "index").unlink()
    assert _git("-C", str(target), "ls-files").strip() == ""
    assert "D  README.md" in _git("-C", str(target), "status", "--porcelain")

    kbw._ensure_git_worktree(repo, target, "wt/t_noidx1")

    assert (admin / "index").stat().st_size > 0
    assert _git("-C", str(target), "ls-files").strip() != ""
    assert _git("-C", str(target), "status", "--porcelain").strip() == ""
    assert _branch_exists(repo, "wt/t_noidx1")


def test_resolve_rebuilds_an_index_less_reused_worktree(repo: Path) -> None:
    """The resolve choke point validates every hand-off return, including a caller-named reuse."""
    named = repo / ".worktrees" / "t_noidx2"
    kbw._ensure_git_worktree(repo, named, "wt/t_noidx2")
    (repo / ".git" / "worktrees" / "t_noidx2" / "index").unlink()
    task = types.SimpleNamespace(
        id="t_noidx2", branch_name="wt/t_noidx2", workspace_path=str(named)
    )

    path, branch = kbw._resolve_worktree_workspace(task)

    assert (path, branch) == (named, "wt/t_noidx2")
    assert _git("-C", str(named), "ls-files").strip() != ""
    assert _git("-C", str(named), "status", "--porcelain").strip() == ""


def test_resolve_fails_closed_when_the_tree_cannot_be_rebuilt(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unready tree with no safe rebuild path must raise, not reach a worker."""
    named = repo / ".worktrees" / "t_closed"
    kbw._ensure_git_worktree(repo, named, "wt/t_closed")
    monkeypatch.setattr(kbw, "_worktree_checkout_ready", lambda *a, **k: "head-unreadable")
    task = types.SimpleNamespace(
        id="t_closed", branch_name="wt/t_closed", workspace_path=str(named)
    )

    with pytest.raises(RuntimeError, match="not checkout-ready \\(head-unreadable\\)"):
        kbw._resolve_worktree_workspace(task)


def test_sweep_releases_the_leftover_admin_write_lock(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`git worktree prune` never removes the admin entry's own index.lock — the sweep must."""
    target = repo / ".worktrees" / "t_lockleft"
    admin = _simulate_killed_add(repo, target, "wt/t_lockleft", create_branch=False)
    assert (admin / "index.lock").exists()
    # Isolate the new unlink from the tree removal so the admin entry survives to be inspected.
    monkeypatch.setattr(kbw, "_cleanup_failed_worktree_add", lambda *a, **k: None)

    kbw._sweep_partial_worktree_add(repo, target, "wt/t_lockleft", delete_branch=False)

    assert not (admin / "index.lock").exists()


def test_sweep_spares_the_repo_index_lock_of_an_unregistered_leftover(repo: Path) -> None:
    """A leftover dir with no admin entry of its own must not cost the repo its live index lock.

    Such a dir carries no `.git` file, so ``git rev-parse --git-dir`` walks UP and answers the
    parent repository's ``.git``. The dir is still ours to remove, but that ``.git`` is not this
    add's admin entry: ``<repo>/.git/index.lock`` is exactly where a concurrent commit in the same
    checkout holds its lock. A killed ``rmtree`` leaves precisely this shape.
    """
    target = repo / ".worktrees" / "t_orphan"
    target.mkdir(parents=True)
    (target / "half-written.md").write_text("x\n", encoding="utf-8")
    repo_lock = repo / ".git" / "index.lock"
    repo_lock.write_bytes(b"")
    lock_before = repo_lock.stat()

    # The shape under test: git resolves the leftover's git-dir to the PARENT repo.
    assert kbw._path_key(kbw._git_abs_path(target, "--git-dir")) == kbw._path_key(
        (repo / ".git").resolve()
    )

    kbw._sweep_partial_worktree_add(repo, target, "wt/t_orphan", delete_branch=False)

    assert not target.exists()  # the unregistered leftover itself is still swept
    assert repo_lock.read_bytes() == b""  # ...but the repo's live lock survives untouched
    assert repo_lock.stat().st_mtime_ns == lock_before.st_mtime_ns
    repo_lock.unlink()
    assert _git("-C", str(repo), "status", "--porcelain").strip() == ""
    assert (repo / "README.md").read_text(encoding="utf-8") == "hello\n"
