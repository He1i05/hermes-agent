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

A checkout that exists but whose git state cannot be read is refused as
``deploy-tree-unreadable root=<path> cause=<why>``: for a card that can write
there, an unprovable tree is not a safe tree. That verdict is *transient*, though —
:func:`deploy_tree_reason_is_transient` tells the dispatcher to book it as host
infrastructure and leave the card retryable instead of parking it for a human.

Scope is deliberately narrow: only cards that can touch that checkout are
asserted, because a global assertion wedges the whole board on update-day (when
the tree legitimately moves) and during the repair itself.

* workspace kind ``worktree`` whose resolved workspace sits inside the deploy
  root — the dispatcher materialises ``<repo>/.worktrees/<task-id>``, so the
  checkout is what the git commands in that card write to; or
* a card body that names the checkout **as something to write to**. That is a
  text heuristic on purpose: the population at risk is exactly the cards that
  name the tree, and it covers hand-authored cards the decomposer never sees.
  Absolute, ``~/…`` and ``$HOME/…`` forms are normalised, so writing the path
  another way does not slip past the guard. A mention only counts when its own
  line carries a write verb and no negation
  (:func:`names_deploy_root_for_write`), because a card that forbids touching the
  tree also names it — and scoping on that parked a scratch-only card
  (``t_73238712``) on the tree's own probe.

Every probe runs with ``GIT_OPTIONAL_LOCKS=0``. A plain ``git status`` takes
``<gitdir>/index.lock`` to refresh the index; a probe killed by its timeout then
strands that 0-byte lock for every later writer (one such lock, from 20:14, sat
in the live checkout). A probe that never opens the lock cannot leak it, and is
not perturbed by a lock someone else holds.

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

_GIT_TIMEOUT_SECONDS = 15
# ``git status`` walks and stats the whole checkout; 20:14 proved 15 s is not a bound while three
# ~200 MB checkouts run on the same disk. Not a speed budget — a bound on a probe we now retry.
_GIT_STATUS_TIMEOUT_SECONDS = 60
_TRUTHY = frozenset({"1", "true", "yes", "on"})

# Absolute and ``~``/``$VAR`` prefixed path tokens in free-form card prose, so a
# path written in another form is normalised before it is compared.
_PATH_TOKEN_RE = re.compile(r"""[~$][^\s`'"()\[\]{}<>|,;]*|/[^\s`'"()\[\]{}<>|,;]*""")

# A line only counts as naming the checkout "for a write" when it carries an action verb...
_WRITE_VERB_RE = re.compile(
    r"\b(?:edit\w*|writ(?:e|es|ten|ing)|patch\w*|modif\w*|commit\w*|"
    r"check(?:ed|ing)?\s*out|checkout\w*|creat\w*|delet\w*|remov\w*|stag\w*|"
    r"add(?:s|ed|ing)?|reset\w*|stash\w*|branch\w*|land\w*|merg\w*|rebas\w*|"
    r"push\w*|cherry-pick\w*|revert\w*|restor\w*|repair\w*|fix\w*|updat\w*|"
    r"upgrad\w*|install\w*|pull(?:ed|ing)?|fetch\w*|unlock\w*|prun\w*|"
    r"repack\w*|run(?:s|ning)?)\b",
    re.IGNORECASE,
)
# ...and is not a statement of what NOT to do. The false block that motivated this
# (``t_73238712``) named the checkout only inside its prohibition: "Do not check out, commit in,
# stash in or reset the deploy checkout …".
_NEGATION_RE = re.compile(
    r"\b(?:do\s+not|don't|dont|does\s+not|never|must\s+not|mustn't|avoid\w*|without|outside|not)\b",
    re.IGNORECASE,
)
# Backoff between probe retries when the tree could not be READ (timeout, lock, transient error).
# A transient unreadable probe is not evidence of an unsafe tree, so it must not park a card.
_TRANSIENT_BACKOFF = (2.0, 4.0)


def _env_of(env: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if env is None else env


def _truthy(raw: Optional[str]) -> bool:
    return str(raw or "").strip().lower() in _TRUTHY


def _probe_env() -> dict[str, str]:
    """Child environment for every probe.

    ``GIT_OPTIONAL_LOCKS=0`` is the correctness fix, not a speed one: a plain ``git status`` takes
    ``<gitdir>/index.lock`` to refresh the index (measured: 1 ``openat`` vs 0 with the flag), and a
    probe killed by its timeout then strands that 0-byte lock for every later writer. A probe that
    never opens the lock cannot leak it, and cannot be perturbed by someone else's.
    """
    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return env


def _git_probe(
    root: Path, *args: str, timeout: float = _GIT_TIMEOUT_SECONDS
) -> tuple[Optional[str], str]:
    """``git -C <root> <args>`` → ``(stdout, cause)``; ``stdout`` is None on failure.

    The cause names WHY the probe failed (``timeout``, ``rc=<n> stderr=…``, ``oserror``) with
    elapsed milliseconds, because "unreadable" with no cause is unrecoverable after the fact.
    Never raises.
    """
    started = time.monotonic()
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True, text=True, timeout=timeout, check=False,
            stdin=subprocess.DEVNULL, env=_probe_env(),
        )
    except subprocess.TimeoutExpired:
        elapsed = int((time.monotonic() - started) * 1000)
        return None, f"timeout timeout_s={timeout:g} elapsed_ms={elapsed}"
    except (OSError, subprocess.SubprocessError) as exc:
        elapsed = int((time.monotonic() - started) * 1000)
        return None, f"oserror {type(exc).__name__} elapsed_ms={elapsed}"
    elapsed = int((time.monotonic() - started) * 1000)
    if result.returncode != 0:
        lines = (result.stderr or "").strip().splitlines()
        first = lines[0][:200] if lines else "no-stderr"
        return None, f"rc={result.returncode} stderr={first!r} elapsed_ms={elapsed}"
    return result.stdout or "", f"ok elapsed_ms={elapsed}"


def _git(root: Path, *args: str, timeout: float = _GIT_TIMEOUT_SECONDS) -> Optional[str]:
    """Run ``git -C <root> <args>``; ``None`` on any failure (never raises)."""
    out, _cause = _git_probe(root, *args, timeout=timeout)
    return out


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


def _root_candidate(
    *, root: Optional[str | Path] = None, env: Optional[Mapping[str, str]] = None,
) -> Optional[Path]:
    """The configured checkout path when it is a directory — WITHOUT running git.

    Scope is decided on the path alone, so an out-of-scope card costs no subprocess at all
    (:func:`deploy_tree_precondition`); the git toplevel verification
    (:func:`deploy_tree_root`) runs only for a card that is actually in scope.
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


def deploy_tree_root(
    *, root: Optional[str | Path] = None, env: Optional[Mapping[str, str]] = None,
) -> Optional[Path]:
    """Resolve the deploy checkout to assert, or ``None`` when there is none.

    Order: the explicit *root*, then ``HERMES_KANBAN_DEPLOY_ROOT``, then
    ``<hermes-home>/hermes-agent``. ``None`` means "no checkout to assert here"
    (missing path, or not itself a git toplevel) — the guard is then inert rather
    than blocking every repo-touching card on a host without that install.
    """
    path = _root_candidate(root=root, env=env)
    if path is None:
        return None
    toplevel = _git(path, "rev-parse", "--show-toplevel")
    if toplevel is None or _resolved(Path(toplevel.strip())) != path:
        return None
    return path


def _root_forms(root: Path) -> set[str]:
    """Every spelling of *root* a card body may plausibly use."""
    forms = {str(root), os.path.normpath(str(root))}
    try:
        home = _resolved(Path.home())
        forms.add("~/" + str(root.relative_to(home)))
    except (ValueError, OSError):
        pass
    return {form for form in forms if form}


def _names_root_in(text: str, forms: set[str], root: Path) -> bool:
    """True when *text* names *root*, in any normalised spelling."""
    if any(form in text for form in forms):
        return True
    for token in _PATH_TOKEN_RE.findall(text):
        expanded = os.path.expandvars(os.path.expanduser(token))
        if os.path.isabs(expanded) and _inside(expanded, root):
            return True
    return False


def names_deploy_root(body: Optional[str], root: Path) -> bool:
    """True when a card body names *root*, in any normalised spelling.

    A mention alone is not a write intent — see :func:`names_deploy_root_for_write`, which is
    what scoping uses.
    """
    if not body:
        return False
    forms = _root_forms(root)
    return any(_names_root_in(line, forms, root) for line in str(body).splitlines())


def names_deploy_root_for_write(body: Optional[str], root: Path) -> bool:
    """True when a card body names *root* AS SOMETHING TO WRITE TO.

    ``names_deploy_root`` is a substring test, so it also matches the sentence that forbids the
    write ("Do not check out, commit in, stash in or reset the deploy checkout …") — which put a
    scratch-only card in scope and parked it ``needs_input`` on the tree's own probe (incident
    ``t_73238712``). A mention therefore only counts when its own line carries a write verb and no
    negation. The kind rule stays separate: a ``worktree`` card whose workspace IS inside the root
    is in scope regardless of prose.

    This errs toward under-scoping, which is the safe direction: an over-scoped card blocks a card
    that cannot touch the tree, while an under-scoped one is still caught by the worktree rule and
    by the card having to name the path at all.
    """
    if not body:
        return False
    forms = _root_forms(root)
    for line in str(body).splitlines():
        if not _names_root_in(line, forms, root):
            continue
        if _NEGATION_RE.search(line):
            continue
        if _WRITE_VERB_RE.search(line):
            return True
    return False


def card_touches_deploy_tree(task, workspace: Optional[str | Path], root: Path) -> bool:
    """True when spawning *task* could write to the deploy checkout *root*.

    Either the resolved worktree workspace sits inside the checkout, or the card body names it
    with a write intent. Everything else (scratch cards, unrelated repos, ``dir`` workspaces) is
    out of scope — a scratch card's own workspace cannot be the checkout.
    """
    root = _resolved(Path(root))
    kind = str(getattr(task, "workspace_kind", "") or "").strip()
    if kind == "worktree" and (
        _inside(workspace, root) or _inside(getattr(task, "workspace_path", None), root)
    ):
        return True
    # A scratch card's workspace cannot be the checkout, so its prose is the only thing that can
    # put it in scope — and only a write intent does. This answer is pure path/text work: a
    # scratch-only card never parks on the checkout's state, not even on a probe.
    return names_deploy_root_for_write(getattr(task, "body", None), root)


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
    if not _truthy(env.get(ALLOW_OFFLANE_ENV)):
        return None
    candidate = _root_candidate(root=root, env=env)
    if candidate is None or not card_touches_deploy_tree(task, workspace, candidate):
        return None
    resolved = deploy_tree_root(root=candidate, env=env)
    if resolved is None:
        return None
    payload = {
        "root": str(resolved),
        "via": f"{ALLOW_OFFLANE_ENV}={env.get(ALLOW_OFFLANE_ENV)}",
        "detail": "off-lane/dirty deploy-tree precondition bypassed for this spawn",
    }
    if reason:
        payload["reason"] = reason
    return payload


def deploy_tree_reason_is_transient(reason: Optional[str]) -> bool:
    """True for a refusal that says the tree could not be READ, not that it is unsafe.

    ``off-lane`` and ``dirty`` are positive evidence that spawning would serve unreviewed WIP.
    An unreadable probe (timeout, a lock, a transient git error) is a host condition: the caller
    books it ``infrastructure`` and leaves the card retryable instead of parking it ``needs_input``.
    """
    return bool(reason) and str(reason).startswith("deploy-tree-unreadable")


def _assert_deploy_tree(resolved: Path) -> Optional[str]:
    """One probe round: ``None`` when the checkout is safe to spawn for, else the named reason."""
    branch, branch_cause = _git_probe(resolved, "rev-parse", "--abbrev-ref", "HEAD")
    head, head_cause = _git_probe(resolved, "rev-parse", "HEAD")
    if branch is None or head is None:
        cause = branch_cause if branch is None else head_cause
        return f"deploy-tree-unreadable root={resolved} cause={cause}"
    branch = branch.strip()
    if branch != LANE_MAIN and not branch.startswith(LANE_PREFIX):
        return f"deploy-tree-off-lane branch={branch} head={head.strip()[:8]}"

    status, status_cause = _git_probe(
        resolved, "status", "--porcelain", timeout=_GIT_STATUS_TIMEOUT_SECONDS
    )
    if status is None:
        return f"deploy-tree-unreadable root={resolved} cause={status_cause}"
    files = sum(1 for line in status.splitlines() if line.strip())
    if files:
        return f"deploy-tree-dirty files={files}"
    return None


def deploy_tree_precondition(
    task, workspace: Optional[str | Path], *,
    root: Optional[str | Path] = None, env: Optional[Mapping[str, str]] = None,
    retries: int = 0,
) -> Optional[str]:
    """``None`` when spawning *task* is safe, else a named refusal reason.

    Pure observation: read-only git probes, no writes, no events. The escape
    hatch is the caller's business (:func:`deploy_tree_bypass`) — this reports
    the tree's actual state, so a bypass can name what it overrode.

    *retries* re-probes a tree that could not be READ (never one that is provably off-lane or
    dirty). The dispatcher passes 2: 15 s of probe colliding with three concurrent checkouts was
    enough to park a clean board once, so one bad reading is not a verdict.
    """
    env = _env_of(env)
    candidate = _root_candidate(root=root, env=env)
    if candidate is None:
        return None
    if not card_touches_deploy_tree(task, workspace, candidate):
        return None
    resolved = deploy_tree_root(root=candidate, env=env)
    if resolved is None:
        return None

    reason = _assert_deploy_tree(resolved)
    attempt = 0
    while deploy_tree_reason_is_transient(reason) and attempt < retries:
        time.sleep(_TRANSIENT_BACKOFF[min(attempt, len(_TRANSIENT_BACKOFF) - 1)])
        attempt += 1
        reason = _assert_deploy_tree(resolved)
    return reason
