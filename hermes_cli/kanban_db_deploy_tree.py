"""Pre-dispatch guard: refuse to spawn a repo-touching worker while the deploy
checkout is off-lane or dirty.

The deploy checkout (``<hermes-home>/hermes-agent``) is the tree systemd runs:
every newly spawned worker, every ``hermes`` CLI call and every no-agent cron
script imports it from disk. A card that says "create a feature branch from the
deploy tree and commit there" therefore serves unreviewed WIP to the live
install with no restart and no rollback marker (incident 2026-11-10, measured at
branch ``upstream/…`` + 15 uncommitted files for ~30 minutes).

``~/.hermes/scripts/deploy_tree_guard.py`` already *detects* that state, but it
runs on a 6-hourly cron — far too late. This module is the prevention half: a
named, sticky refusal at the spawn seam in
:func:`hermes_cli.kanban_db_dispatch._dispatch_lane_task`.

Two facts are asserted about the deploy root, worded with
``deploy_tree_guard.py``'s vocabulary so an operator greps once:

* ``git -C <root> rev-parse --abbrev-ref HEAD`` is ``carry/*`` or ``main`` —
  otherwise ``deploy-tree-off-lane branch=<b> head=<sha8>``;
* ``git -C <root> status --porcelain`` is empty — otherwise
  ``deploy-tree-dirty files=<n>``.

A checkout that exists but is not a git worktree is refused as
``deploy-tree-not-a-repo root=<path>``, and one whose git state cannot be read is
refused as ``deploy-tree-unreadable root=<path> attempts=<n>``. For a card that
can write there, an unprovable tree is not a safe tree — but an unprovable tree
is not a *human decision* either. Probes therefore classify failure explicitly
(:func:`deploy_tree_assessment`): a transient one (timeout, exec failure, a
``status`` that keeps hitting a lock) is retried on a bounded backoff ladder and,
once exhausted, booked as infrastructure and retried on a later tick; only a
persistent, named tree state (off-lane, dirty, not a git worktree) parks the card
``needs_input`` for a human. The failing probe's exit code, stderr and attempt
count travel on the event, so a refusal is diagnosable after the fact.

Scope is deliberately narrow: only cards that can touch that checkout are
asserted, because a global assertion wedges the whole board on update-day (when
the tree legitimately moves) and during the repair itself.

* workspace kind ``worktree`` whose resolved workspace sits inside the deploy
  root — the dispatcher materialises ``<repo>/.worktrees/<task-id>``, so the
  checkout is what the git commands in that card write to; or
* a card body that *names* the checkout. That is a text heuristic on purpose:
  the population at risk is exactly the cards that name the tree, and it covers
  hand-authored cards the decomposer never sees. Absolute, ``~/…`` and
  ``$HOME/…`` forms are normalised, so writing the path another way does not
  slip past the guard.

Environment (read at call time, never at import, so tests and a dispatcher
restart are not needed to change either):

``HERMES_KANBAN_DEPLOY_ROOT``
    Absolute path of the deploy checkout to assert. Defaults to
    ``<hermes-home>/hermes-agent`` — the conventional install of the Hermes home
    the dispatcher serves (never a hardcoded ``~/.hermes``). An unset env var on
    an install whose checkout lives elsewhere leaves the guard inert.
``HERMES_ALLOW_OFFLANE_DEPLOY_TREE``
    ``1``/``true``/``yes``/``on`` bypasses the check for every card — the
    dispatcher consults :func:`deploy_tree_bypass` before acting on a reason.
    This is the escape hatch a repo-touching *repair* card needs — otherwise the
    guard blocks its own fix. The dispatcher records a ``deploy_tree_bypassed``
    event (naming the state it overrode) on the card it lets through, so a
    bypass is never invisible.

The probes are read-only (``rev-parse``/``status``) and bound to the deploy root
itself: ``git -C <dir>`` walks up to an enclosing repository, so the toplevel is
verified against the root before any branch is believed.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from typing import Optional

DEPLOY_ROOT_ENV = "HERMES_KANBAN_DEPLOY_ROOT"
ALLOW_OFFLANE_ENV = "HERMES_ALLOW_OFFLANE_DEPLOY_TREE"

# ``<hermes-home>/hermes-agent`` — the conventional install directory. The home
# is resolved through hermes_constants so a profile or a test-scoped HERMES_HOME
# never turns into a hardcoded path.
DEPLOY_SUBDIR = "hermes-agent"

# The lanes a deploy checkout may sit on: the newest carry/* integration lane,
# or the ``main`` upstream mirror.
LANE_PREFIX = "carry/"
LANE_MAIN = "main"

_GIT_TIMEOUT_SECONDS = 5
# A probe that cannot finish is retried, never turned into a human gate: the
# 2026-12-02 incident was a momentary git stall booked as ``needs_input``. The
# ladder is bounded so one refused spawn stays well inside a dispatch tick:
# 3 x 5 s + 1.5 s of backoff = 16.5 s worst case.
_PROBE_ATTEMPTS = 3
_PROBE_BACKOFF_SECONDS = (0.5, 1.0, 2.0)
# Patchable so tests can assert the retry ladder without sleeping, and one git
# invocation without touching the global ``subprocess`` module.
_sleep = time.sleep
_run_git = subprocess.run
_TRUTHY = frozenset({"1", "true", "yes", "on"})

# Absolute and ``~``/``$VAR`` prefixed path tokens in free-form card prose, so a
# path written in another form is normalised before it is compared.
_PATH_TOKEN_RE = re.compile(r"""[~$][^\s`'"()\[\]{}<>|,;]*|/[^\s`'"()\[\]{}<>|,;]*""")


def _env_of(env: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if env is None else env


def _truthy(raw: Optional[str]) -> bool:
    return str(raw or "").strip().lower() in _TRUTHY


@dataclass(frozen=True)
class GitProbe:
    """One named git probe's outcome, including why it failed.

    ``transient`` means every attempt failed in a way that proves nothing about
    the tree (timeout, spawn failure, or — for a probe whose non-zero exit is a
    lock/unreadable answer — an exit failure that persisted through the ladder).
    """

    ok: bool
    stdout: str = ""
    exit_code: Optional[int] = None
    stderr: str = ""
    attempts: int = 0
    transient: bool = False


def _backoff(attempt: int) -> None:
    _sleep(_PROBE_BACKOFF_SECONDS[min(attempt - 1, len(_PROBE_BACKOFF_SECONDS) - 1)])


def _probe_git(
    root: Path, *args: str, retry_exit_codes: bool = False, attempts: int = _PROBE_ATTEMPTS,
) -> GitProbe:
    """Run ``git -C <root> <args>`` up to *attempts* times, classifying failure.

    ``OSError``/``subprocess.SubprocessError`` (timeout, exec failure) are
    transient and retried on ``_PROBE_BACKOFF_SECONDS``. A completed non-zero
    exit is the probe's own answer unless *retry_exit_codes* is set:
    ``status --porcelain`` and the identity probes (``rev-parse``) then treat it
    as an unreadable answer — a momentary ``index.lock`` or an unreadable HEAD is
    exactly the kind of stall that parked cards for a human — and retry it. In
    both modes ``transient`` is True only once the whole ladder failed.
    """
    attempts = max(1, attempts)
    stderr = ""
    exit_code: Optional[int] = None
    for attempt in range(1, attempts + 1):
        try:
            result = _run_git(
                ["git", "-C", str(root), *args],
                capture_output=True, text=True, timeout=_GIT_TIMEOUT_SECONDS, check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            exit_code, stderr = None, f"{type(exc).__name__}: {exc}"
            if attempt < attempts:
                _backoff(attempt)
            continue
        if result.returncode != 0 and retry_exit_codes and attempt < attempts:
            exit_code, stderr = result.returncode, result.stderr or ""
            _backoff(attempt)
            continue
        return GitProbe(
            ok=result.returncode == 0,
            stdout=result.stdout or "",
            exit_code=result.returncode,
            stderr=result.stderr or "",
            attempts=attempt,
            transient=bool(retry_exit_codes and result.returncode != 0),
        )
    return GitProbe(ok=False, exit_code=exit_code, stderr=stderr, attempts=attempts, transient=True)


def _resolved(path: Path) -> Path:
    try:
        return path.resolve(strict=False)
    except (OSError, RuntimeError):
        return path


def _inside(path: Optional[str | Path], root: Path) -> bool:
    """True when *path* is *root* or sits below it (both resolved)."""
    if path is None or str(path).strip() == "":
        return False
    candidate = _resolved(Path(str(path)).expanduser())
    return candidate == root or root in candidate.parents


def deploy_tree_root(
    *, root: Optional[str | Path] = None, env: Optional[Mapping[str, str]] = None,
) -> Optional[Path]:
    """Resolve the deploy checkout directory to assert, or ``None`` when absent.

    Order: the explicit *root*, then ``HERMES_KANBAN_DEPLOY_ROOT``, then
    ``<hermes-home>/hermes-agent``. ``None`` means "there is no directory to
    assert here" — the guard is inert rather than blocking every repo-touching
    card on a host without that install. An existing directory is in scope even
    before git can read it: :func:`deploy_tree_assessment` classifies "dir is not
    a git worktree" as a named, bypassable refusal instead of silently skipping
    the guard.
    """
    env = _env_of(env)
    if root is None:
        raw = str(env.get(DEPLOY_ROOT_ENV) or "").strip()
        if raw:
            root = Path(os.path.expandvars(os.path.expanduser(raw)))
        else:
            from hermes_constants import get_default_hermes_root

            root = get_default_hermes_root() / DEPLOY_SUBDIR
    path = _resolved(Path(root).expanduser())
    return path if path.is_dir() else None


def _root_forms(root: Path) -> set[str]:
    """Every spelling of *root* a card body may plausibly use."""
    forms = {str(root), os.path.normpath(str(root))}
    try:
        home = _resolved(Path.home())
        forms.add("~/" + str(root.relative_to(home)))
    except (ValueError, OSError):
        pass
    return {form for form in forms if form}


def names_deploy_root(body: Optional[str], root: Path) -> bool:
    """True when a card body names *root*, in any normalised spelling."""
    if not body:
        return False
    text = str(body)
    if any(form in text for form in _root_forms(root)):
        return True
    for token in _PATH_TOKEN_RE.findall(text):
        expanded = os.path.expandvars(os.path.expanduser(token))
        if os.path.isabs(expanded) and _inside(expanded, root):
            return True
    return False


def card_touches_deploy_tree(task, workspace: Optional[str | Path], root: Path) -> bool:
    """True when spawning *task* could write to the deploy checkout *root*.

    Either the resolved worktree workspace sits inside the checkout, or the card
    body names it. Everything else (scratch cards, unrelated repos, ``dir``
    workspaces) is out of scope.
    """
    root = _resolved(Path(root))
    kind = str(getattr(task, "workspace_kind", "") or "").strip()
    if kind == "worktree" and (
        _inside(workspace, root) or _inside(getattr(task, "workspace_path", None), root)
    ):
        return True
    return names_deploy_root(getattr(task, "body", None), root)


def deploy_tree_bypass(
    task, workspace: Optional[str | Path], *,
    root: Optional[str | Path] = None, env: Optional[Mapping[str, str]] = None,
    reason: Optional[str] = None,
) -> Optional[dict]:
    """The escape-hatch event payload when this spawn is explicitly allowed.

    ``None`` unless the card is in scope AND ``HERMES_ALLOW_OFFLANE_DEPLOY_TREE``
    is truthy. The caller passes the refusal *reason* it overrode and appends the
    returned payload as a ``deploy_tree_bypassed`` event, so a bypass always
    leaves a trace on the card — including which tree state it let through.
    """
    env = _env_of(env)
    resolved = deploy_tree_root(root=root, env=env)
    if resolved is None:
        return None
    if not _truthy(env.get(ALLOW_OFFLANE_ENV)):
        return None
    if not card_touches_deploy_tree(task, workspace, resolved):
        return None
    payload = {
        "root": str(resolved),
        "via": f"{ALLOW_OFFLANE_ENV}={env.get(ALLOW_OFFLANE_ENV)}",
        "detail": "off-lane/dirty deploy-tree precondition bypassed for this spawn",
    }
    if reason:
        payload["reason"] = reason
    return payload


@dataclass(frozen=True)
class DeployTreeAssessment:
    """A deploy-tree verdict: the named reason (None when safe) plus evidence.

    ``transient`` separates "the tree could not be read" from "the tree is in a
    state a human must judge" (off-lane, dirty, not a git worktree). The
    dispatcher books a transient verdict as infrastructure and retries it; only a
    persistent verdict becomes a ``needs_input`` block. The probe's exit code,
    stderr and attempt count ride along so a refusal is diagnosable after the
    fact (the 2026-12-02 refusals had none of this).
    """

    reason: Optional[str] = None
    root: Optional[Path] = None
    probe: str = ""
    attempts: int = 0
    exit_code: Optional[int] = None
    stderr: str = ""
    transient: bool = False

    def event_payload(self) -> dict:
        """JSON-safe evidence for a ``deploy_tree_refused`` / ``spawn_failed`` event."""
        return {
            "root": str(self.root) if self.root is not None else None,
            "transient": self.transient,
            "probe": self.probe,
            "probe_attempts": self.attempts,
            "probe_exit_code": self.exit_code,
            "probe_stderr": (self.stderr or "").strip()[:400],
        }


def _verdict(
    probe: GitProbe, root: Path, name: str, reason: str, *, transient: bool = False,
) -> DeployTreeAssessment:
    return DeployTreeAssessment(
        reason=reason, root=root, probe=name, attempts=probe.attempts,
        exit_code=probe.exit_code, stderr=probe.stderr, transient=transient,
    )


def _transient_verdict(probe: GitProbe, root: Path, name: str) -> DeployTreeAssessment:
    return _verdict(
        probe, root, name,
        f"deploy-tree-unreadable root={root} attempts={probe.attempts}",
        transient=True,
    )


def deploy_tree_assessment(
    task, workspace: Optional[str | Path], *,
    root: Optional[str | Path] = None, env: Optional[Mapping[str, str]] = None,
) -> Optional[DeployTreeAssessment]:
    """Classify the deploy checkout for this spawn, or ``None`` when out of scope.

    Each fact gets its own probe so the reason is *named* rather than inferred
    from a failure to shell out: ``--is-inside-work-tree``/``--show-toplevel``
    for "not a git worktree", ``--abbrev-ref HEAD`` for the lane,
    ``status --porcelain`` for dirtiness. Transient probe failures (timeout,
    spawn failure, a ``status`` that keeps hitting a lock) are retried on a
    bounded backoff ladder and only reported as transient once it is exhausted.
    """
    env = _env_of(env)
    resolved = deploy_tree_root(root=root, env=env)
    if resolved is None:
        return None
    if not card_touches_deploy_tree(task, workspace, resolved):
        return None

    inside = _probe_git(resolved, "rev-parse", "--is-inside-work-tree")
    if inside.transient:
        return _transient_verdict(inside, resolved, "is-inside-work-tree")
    if not inside.ok or inside.stdout.strip().lower() != "true":
        return _verdict(inside, resolved, "is-inside-work-tree",
                        f"deploy-tree-not-a-repo root={resolved}")

    toplevel = _probe_git(resolved, "rev-parse", "--show-toplevel")
    if toplevel.transient:
        return _transient_verdict(toplevel, resolved, "show-toplevel")
    if not toplevel.ok or _resolved(Path(toplevel.stdout.strip())) != resolved:
        # ``git -C <dir>`` walks up: a dir inside some other repo is not itself
        # the checkout this guard is about.
        return _verdict(toplevel, resolved, "show-toplevel",
                        f"deploy-tree-not-a-repo root={resolved}")

    # An identity probe that cannot answer proves nothing about the lane, so it
    # retries its own failure too: once the ladder is exhausted the verdict is
    # transient (infrastructure, retried), never the human gate ``needs_input``.
    branch_probe = _probe_git(
        resolved, "rev-parse", "--abbrev-ref", "HEAD", retry_exit_codes=True,
    )
    if not branch_probe.ok:
        return _transient_verdict(branch_probe, resolved, "abbrev-ref")

    head_probe = _probe_git(resolved, "rev-parse", "HEAD", retry_exit_codes=True)
    if not head_probe.ok:
        return _transient_verdict(head_probe, resolved, "rev-parse-head")

    branch = branch_probe.stdout.strip()
    if branch != LANE_MAIN and not branch.startswith(LANE_PREFIX):
        return _verdict(
            branch_probe, resolved, "abbrev-ref",
            f"deploy-tree-off-lane branch={branch} head={head_probe.stdout.strip()[:8]}",
        )

    # A non-zero ``status`` is an unreadable tree, not a dirty one (dirtiness is
    # exit 0 with porcelain output): a momentary ``index.lock`` retries, then
    # retries the card instead of parking it for a human.
    status = _probe_git(resolved, "status", "--porcelain", retry_exit_codes=True)
    if status.transient or not status.ok:
        return _transient_verdict(status, resolved, "status")
    files = sum(1 for line in status.stdout.splitlines() if line.strip())
    if files:
        return _verdict(status, resolved, "status", f"deploy-tree-dirty files={files}")
    return DeployTreeAssessment(root=resolved, probe="status", attempts=status.attempts, exit_code=0)


def deploy_tree_precondition(
    task, workspace: Optional[str | Path], *,
    root: Optional[str | Path] = None, env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """``None`` when spawning *task* is safe, else a named refusal reason.

    String view of :func:`deploy_tree_assessment` for callers that only need the
    reason (the dispatcher uses the assessment to tell transient from
    persistent). Pure observation: read-only probes, no writes, no events. The
    escape hatch is the caller's business (:func:`deploy_tree_bypass`) — this
    reports the tree's actual state, so a bypass can name what it overrode.
    """
    assessment = deploy_tree_assessment(task, workspace, root=root, env=env)
    return None if assessment is None else assessment.reason
