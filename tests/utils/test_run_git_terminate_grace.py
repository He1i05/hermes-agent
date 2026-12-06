"""``utils.git.run_git`` — one git command, and how a timeout ends it.

A SIGKILL mid-write strands git's own lock files (``index.lock``, ``commit-graph-chain.lock``):
git only unlinks them on a clean exit or after SIGTERM. ``terminate_grace`` exists so callers
whose git MUTATES a repository get SIGTERM first; these tests pin that with a stand-in git.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from utils.git import run_git


def test_run_git_returns_output_from_the_default_path(tmp_path: Path) -> None:
    result = run_git(["--version"], cwd=tmp_path, env=dict(os.environ), timeout=60)
    assert result.returncode == 0
    assert "git version" in (result.stdout or "")


def _fake_git(tmp_path: Path, trap: str) -> str:
    """An executable that behaves like a git that will not finish, honouring *trap*."""
    script = tmp_path / "fake-git"
    script.write_text(f"#!/bin/sh\n{trap}\nwhile :; do :; done\n", encoding="utf-8")
    script.chmod(0o755)
    return str(script)


@pytest.mark.platforms("posix")
def test_terminate_grace_sigterms_so_git_can_clean_up(tmp_path: Path) -> None:
    """SIGTERM first: the child gets to run its handler (git's own lock unlink) before we give up."""
    marker = tmp_path / "saw-term"
    git = _fake_git(tmp_path, f'trap \'echo term > "{marker}"; exit 0\' TERM')
    with pytest.raises(subprocess.TimeoutExpired):
        run_git(
            [], cwd=tmp_path, env=dict(os.environ), timeout=0.5,
            git=git, terminate_grace=10.0,
        )
    assert marker.exists(), "the child never saw SIGTERM; it was SIGKILLed instead"


@pytest.mark.platforms("posix")
def test_terminate_grace_still_kills_a_child_that_ignores_sigterm(tmp_path: Path) -> None:
    """The grace is bounded: a child that traps TERM away is SIGKILLed, not waited on forever."""
    git = _fake_git(tmp_path, "trap '' TERM")
    with pytest.raises(subprocess.TimeoutExpired):
        run_git(
            [], cwd=tmp_path, env=dict(os.environ), timeout=0.5,
            git=git, terminate_grace=0.5,
        )
