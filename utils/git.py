"""Run one git command and return its result.

The caller owns everything that makes the call safe for a given repository: the argv
hardening and the environment (``hermes_cli._subprocess_compat`` builds both), and which
``git`` executable to run.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence


def run_git(
    args: Sequence[str],
    *,
    cwd: str | os.PathLike[str] | None,
    env: Mapping[str, str] | None,
    timeout: float,
    git: str = "git",
    terminate_grace: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``git *args`` with output captured as UTF-8 text and stdin closed.

    A non-zero exit is returned, not raised. ``OSError`` (git missing, ``cwd`` gone) and
    ``subprocess.TimeoutExpired`` propagate to the caller.

    ``terminate_grace`` changes *how* a timeout kills git, for callers whose git mutates the
    repository: SIGTERM first and SIGKILL only after the grace, so git deletes its own
    ``index.lock`` and tmp files on the way out. ``subprocess.run(timeout=)`` SIGKILLs, which
    stranded exactly those files when a ``git status``/``git worktree add`` was killed mid-write.
    The timeout is still reported as ``TimeoutExpired`` — callers see one failure shape.
    """
    if terminate_grace is None:
        return subprocess.run(
            [git, *args],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    proc = subprocess.Popen(
        [git, *args],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            out, err = proc.communicate(timeout=terminate_grace)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                out, err = proc.communicate(timeout=terminate_grace)
            except subprocess.TimeoutExpired:
                out, err = "", ""
        raise subprocess.TimeoutExpired(
            [git, *args], timeout, output=out, stderr=err
        ) from None
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
