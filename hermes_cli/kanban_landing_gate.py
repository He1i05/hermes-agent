"""Commit-ancestry landing gate for Kanban landing cards.

A *landing* card claims its work is **landed on** a target branch (for example
``carry/v1.1.1-lane``).  Commits that exist only on a branch — or in an open PR —
are *branch staged*, not landed: the 2026-12-29 board audit found landing card
``t_c3e4b955`` closed ``done`` while ``carry/v1.1.1-lane`` HEAD had not advanced
(``git merge-base --is-ancestor 941c20c9e5 carry/v1.1.1-lane`` exited 1).

:func:`verify_landing` reports exactly one of two states and never conflates
them:

``landed``
    ``git -C <repo> merge-base --is-ancestor <tip> <target>`` exits 0 — or, with
    cherry-pick equivalence allowed, ``git -C <repo> cherry <target> <tip>``
    lists only ``-`` lines: every commit of ``tip`` has a patch-id equivalent on
    ``target``, i.e. the tip was cherry-picked rather than merged.
``branch_staged``
    The tip resolves but the target branch does not contain it (also the state
    when a ref cannot be resolved).  :meth:`LandingGateResult.refusal_reason`
    names the exact command the gate ran and its exit code, so the reviewer
    returns the card with ``kanban_request_changes`` (or ``kanban_block``) on
    that text instead of a generic "not landed" message.

Only read-only git verbs run (``rev-parse``, ``merge-base``, ``cherry``) under a
scrubbed env and a timeout; no board DB is opened.

CLI: ``hermes kanban landing-gate <tip> --target <branch> [--repo <path>]
[--no-cherry-pick-equivalence] [--json]`` — exit 0 landed, 1 branch staged.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from dataclasses import dataclass
from typing import Any, Optional

__all__ = [
    "BRANCH_STAGED",
    "LANDED",
    "METHOD_ANCESTOR",
    "METHOD_CHERRY_PICK_EQUIVALENT",
    "GitCheck",
    "LandingGateResult",
    "cmd_landing_gate",
    "verify_landing",
]

LANDED = "landed"
BRANCH_STAGED = "branch_staged"
METHOD_ANCESTOR = "ancestor"
METHOD_CHERRY_PICK_EQUIVALENT = "cherry_pick_equivalent"

_GIT_TIMEOUT_S = 15.0


@dataclass(frozen=True)
class GitCheck:
    """One git invocation: the exact command line and its exit code."""

    command: str
    exit_code: int


@dataclass(frozen=True)
class LandingGateResult:
    """Verdict of :func:`verify_landing`."""

    state: str
    method: Optional[str]
    repo: str
    tip: str
    tip_sha: Optional[str]
    target: str
    target_sha: Optional[str]
    checks: tuple[GitCheck, ...]
    detail: str

    @property
    def landed(self) -> bool:
        return self.state == LANDED

    def failing_check(self) -> Optional[GitCheck]:
        """The first non-zero check, or ``None`` when every check passed."""
        for check in self.checks:
            if check.exit_code != 0:
                return check
        return None

    def decisive_failure(self) -> Optional[GitCheck]:
        """The check a refusal must quote: the ancestry probe when it ran, else the first failure."""
        for check in self.checks:
            if "merge-base --is-ancestor" in check.command:
                if check.exit_code != 0:
                    return check
                break
        return self.failing_check()

    def refusal_reason(self) -> str:
        """Text for ``kanban_request_changes``/``kanban_block``; empty when landed.

        Always quotes the exact command and exit code that failed, so a reviewer
        never files a generic "not landed" message.
        """
        if self.landed:
            return ""
        check = self.decisive_failure()
        command = check.command if check else "(no git command ran)"
        code = check.exit_code if check else -1
        target = f"{self.target} ({self.target_sha})" if self.target_sha else repr(self.target)
        return (
            f"LANDING GATE REFUSED: {self.tip} is not landed on {target} — "
            f"state={self.state}. Ran `{command}` -> exit {code}. {self.detail}. "
            "Branch staged is not landed: return the card with kanban_request_changes "
            "(or kanban_block) quoting this command and exit code until the target branch "
            "contains the tip."
        )

    def as_metadata(self) -> dict[str, Any]:
        """Completion-metadata shape: every check, in order, with its exit code."""
        return {
            "state": self.state,
            "landed": self.landed,
            "method": self.method,
            "repo": self.repo,
            "tip": self.tip,
            "tip_sha": self.tip_sha,
            "target": self.target,
            "target_sha": self.target_sha,
            "detail": self.detail,
            "checks": [
                {"command": check.command, "exit_code": check.exit_code} for check in self.checks
            ],
        }


def _git_env() -> dict[str, str]:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C"}
    for key in ("HOME", "USER", "LOGNAME", "TMPDIR"):
        value = os.environ.get(key)
        if value:
            env[key] = value
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_PAGER"] = "cat"
    return env


def _run_git(repo: str, args: tuple[str, ...]) -> tuple[int, str, GitCheck]:
    command = ["git", "-C", repo, *args]
    rendered = shlex.join(command)
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            env=_git_env(),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 127, "", GitCheck(rendered, 127)
    return proc.returncode, proc.stdout.strip(), GitCheck(rendered, proc.returncode)


def _resolve_ref(repo: str, ref: str, checks: list[GitCheck]) -> Optional[str]:
    rc, out, check = _run_git(repo, ("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"))
    checks.append(check)
    if rc != 0 or not out:
        return None
    return out.splitlines()[0].strip()


def _cherry_pick_equivalent(
    repo: str, tip_sha: str, target_sha: str, checks: list[GitCheck]
) -> tuple[bool, str]:
    """True when every commit of *tip* has a patch-id equivalent on *target*.

    ``git cherry <target> <tip>`` prints one line per commit in ``<target>..<tip>``:
    ``- <sha>`` when an equivalent patch exists upstream (target), ``+ <sha>`` when
    it does not.  All ``-`` lines and at least one line is equivalence.
    """
    rc, out, check = _run_git(repo, ("cherry", target_sha, tip_sha))
    checks.append(check)
    if rc != 0:
        return False, f"`{check.command}` exited {rc} — cherry-pick equivalence could not be checked"
    lines = [line for line in out.splitlines() if line.strip()]
    if not lines:
        return False, f"{tip_sha} adds no commit over {target_sha} (git cherry printed nothing)"
    unmatched = [line[2:].strip() for line in lines if not line.startswith("- ")]
    if unmatched:
        shown = ", ".join(unmatched[:5])
        more = f" (+{len(unmatched) - 5} more)" if len(unmatched) > 5 else ""
        return False, (
            f"{len(unmatched)} of {len(lines)} commit(s) of {tip_sha} have no equivalent "
            f"patch on {target_sha}: {shown}{more}"
        )
    return True, (
        f"all {len(lines)} commit(s) of {tip_sha} have an equivalent patch on {target_sha} "
        "(cherry-picked, not merged)"
    )


def verify_landing(
    repo: str,
    tip: str,
    target: str,
    *,
    allow_cherry_pick_equivalence: bool = True,
) -> LandingGateResult:
    """Verify *tip* is landed on the *target* branch of *repo*.

    *tip* and *target* may be any commit-ish the repo resolves (a SHA, a branch
    name); both are resolved to full commit SHAs first so the ancestry probe runs
    on an immutable pair.  ``branch_staged`` is returned when the ancestry probe
    exits non-zero and no cherry-pick equivalence is accepted.
    """
    repo = str(repo)
    checks: list[GitCheck] = []

    tip_sha = _resolve_ref(repo, tip, checks)
    if tip_sha is None:
        return LandingGateResult(
            state=BRANCH_STAGED,
            method=None,
            repo=repo,
            tip=tip,
            tip_sha=None,
            target=target,
            target_sha=None,
            checks=tuple(checks),
            detail=f"tip {tip!r} does not resolve to a commit — nothing is staged to land",
        )
    target_sha = _resolve_ref(repo, target, checks)
    if target_sha is None:
        return LandingGateResult(
            state=BRANCH_STAGED,
            method=None,
            repo=repo,
            tip=tip,
            tip_sha=tip_sha,
            target=target,
            target_sha=None,
            checks=tuple(checks),
            detail=f"target {target!r} does not resolve to a commit — landing cannot be verified",
        )

    rc, _, check = _run_git(repo, ("merge-base", "--is-ancestor", tip_sha, target_sha))
    checks.append(check)
    if rc == 0:
        return LandingGateResult(
            state=LANDED,
            method=METHOD_ANCESTOR,
            repo=repo,
            tip=tip,
            tip_sha=tip_sha,
            target=target,
            target_sha=target_sha,
            checks=tuple(checks),
            detail=f"{tip} ({tip_sha}) is an ancestor of {target} ({target_sha})",
        )

    if not allow_cherry_pick_equivalence:
        return LandingGateResult(
            state=BRANCH_STAGED,
            method=None,
            repo=repo,
            tip=tip,
            tip_sha=tip_sha,
            target=target,
            target_sha=target_sha,
            checks=tuple(checks),
            detail=(
                f"{tip} ({tip_sha}) is not an ancestor of {target} ({target_sha}); "
                "cherry-pick equivalence was not checked"
            ),
        )

    equivalent, detail = _cherry_pick_equivalent(repo, tip_sha, target_sha, checks)
    if equivalent:
        return LandingGateResult(
            state=LANDED,
            method=METHOD_CHERRY_PICK_EQUIVALENT,
            repo=repo,
            tip=tip,
            tip_sha=tip_sha,
            target=target,
            target_sha=target_sha,
            checks=tuple(checks),
            detail=detail,
        )
    return LandingGateResult(
        state=BRANCH_STAGED,
        method=None,
        repo=repo,
        tip=tip,
        tip_sha=tip_sha,
        target=target,
        target_sha=target_sha,
        checks=tuple(checks),
        detail=detail,
    )


def cmd_landing_gate(args: Any) -> int:
    """CLI handler for ``hermes kanban landing-gate`` (exit 0 landed, 1 not landed)."""
    result = verify_landing(
        getattr(args, "repo", None) or ".",
        args.tip,
        args.target,
        allow_cherry_pick_equivalence=not getattr(args, "no_cherry_pick_equivalence", False),
    )
    if getattr(args, "json", False):
        payload = result.as_metadata()
        payload["refusal"] = result.refusal_reason() or None
        print(json.dumps(payload, sort_keys=True))
    elif result.landed:
        check = result.checks[-1]
        print(
            f"LANDED {result.tip} on {result.target} ({result.method}) — "
            f"`{check.command}` exit {check.exit_code}"
        )
    else:
        print(result.refusal_reason())
    return 0 if result.landed else 1
