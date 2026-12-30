"""Kanban decomposer — fan a triage task out into a graph of child tasks.

Invoked by ``hermes kanban decompose [task_id | --all]`` and the gateway
dispatcher's auto-decompose path. Reads the profile roster (with
descriptions), asks the auxiliary LLM for a task graph in JSON, then
atomically creates the children, links them under the root, and flips the
root ``triage -> todo``. The root stays alive as parent of every leaf child so
it wakes back up when the graph completes and its assignee (the orchestrator
profile) can judge completion and add more work.

Mirrors ``kanban_specify`` (lazy aux import, lenient parse, never raises on
expected failures). ``fanout=false`` collapses to the ``specify`` behaviour
(tighten + promote, no children), making ``decompose`` a strict superset.
Unknown assignees are rewritten to ``default_assignee`` — a child NEVER ends
up with ``assignee=None``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_graph import decompose_triage_task
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import profiles as profiles_mod
from hermes_cli.kanban_specify import (
    _call_aux, _extract_json_blob, _load_triage_task, _task_prompt_fields, _title_body,
)
from hermes_cli.kanban_specify import _profile_author as _specify_author

logger = logging.getLogger(__name__)


# Pipeline stage order of a decomposition: implement -> review -> operator gate.
# Operator gates (hermes-gateway restart, downtime/boot-window compaction,
# live-config flips, USER GATE cards) sit strictly DOWNSTREAM of code review:
# review must never wait behind a downtime window (2026-12-29 audit, defect 3).
_PIPELINE_STAGES = ("implement", "review", "operator_gate")

_ORDERING_RULES = {
    "implement": (
        "Implementing children never wait on a review or an operator gate: keep "
        "\"parents\" empty or pointed at earlier implementing inputs."
    ),
    "review": (
        "Review/verify/land children depend on implementing children ONLY. A review "
        "child must never name an operator-gate child in \"parents\" — review never "
        "waits behind a downtime window."
    ),
    "operator_gate": (
        "Operator gates (hermes-gateway restart, downtime/boot-window compaction, "
        "live-config flip, any USER GATE card) are SEPARATE downstream cards: create "
        "them after review, with the review child's index in \"parents\", never "
        "between implement and review and never routed through review."
    ),
}


def operator_gate_ordering_rules() -> str:
    """Rendered pipeline-order contract, one line per stage in pipeline order.

    ``_SYSTEM_PROMPT`` embeds this block so the prompt cannot drift from
    :data:`_PIPELINE_STAGES`; ``_clean_children`` enforces the same order
    deterministically when the model ignores it.
    """
    lines = [
        "",
        "Pipeline order is implement -> review -> operator gate "
        "(operator gates are strictly downstream of review):",
    ]
    lines.extend(f"  - [{stage}] {_ORDERING_RULES[stage]}" for stage in _PIPELINE_STAGES)
    return "\n".join(lines) + "\n"


_SYSTEM_PROMPT = """You are the Kanban decomposer for the Hermes Agent board.

A user dropped a rough idea into the Triage column. Your job is to break it
into a small graph of concrete child tasks and route each one to the best-
matching profile from the available roster.

You will be given:
  - The original task title and body
  - The list of available profiles (each with name + description)
  - The fallback "default_assignee" used when no profile fits

Output a single JSON object with this exact shape:

  {
    "fanout": true,
    "rationale": "<one sentence on why this decomposition>",
    "tasks": [
      {
        "title": "<concrete task title, imperative voice, <= 80 chars>",
        "body":  "<detailed spec for the worker on this child task>",
        "assignee": "<profile name from the roster, or null for default>",
        "parents": [<int>, ...],
        "workspace_kind": "worktree" | null
      },
      ...
    ]
  }

Rules:
  - "parents" is a list of INDICES (0-based) into this same "tasks" list,
    expressing actual data dependencies. Tasks with no parents run in
    PARALLEL. Tasks with parents wait until every parent completes.
  - Prefer parallelism for work that is genuinely independent. A task that
    verifies, reviews or lands another task's output is NOT independent:
    give it that task's index in "parents" so it stays in todo until the
    work it judges exists. Two tasks that would write to the same working
    tree are never independent either.
  - The LEADING verb of a child title decides whether it is a review child
    or an implementation child. "Review/Verify/Validate/QA/Audit/Land the ..."
    is a review child: assign it to the reviewer profile and make it wait on
    the implementing siblings. Any implementation verb — "Lower ...", "Tune
    ...", "Cap ...", "Fix ...", "Add ...", "Update ..." — is an implementation
    child even when a later word says "validate" or "verify" (e.g. "Lower WAL
    journal limit and validate retention caps sum" is implementation work,
    never a review child, and never the reviewer profile).
  - Use 2-6 tasks for normal work. Don't create 20 tiny tasks. Don't
    cram everything into 1 task.
  - Pick assignees from the roster by matching the task to the profile's
    DESCRIPTION (not just the name). When nothing matches well, use null
    and the system will route to the default_assignee.
  - Each child task body is what a fresh worker will read with no other
    context — be specific about goal, approach, and acceptance criteria.
    Never assert a machine fact the worker cannot re-check (a commit SHA,
    "the tree is clean"): name the command that reads it instead.
  - Do NOT paste Step-0 knowledge-lookup blocks, the kanban lifecycle
    protocol, or other worker boilerplate into card bodies. The worker
    prelude renders the canonical Step-0 wording once (for wiki-owning
    cards) plus the execution rules; bodies carry only task-specific spec.
  - Slice mega-cards into bounded children: each child should fit one
    worker run (clear deliverable, verifiable acceptance). If a body would
    need several independent deliverables, split it into multiple children
    with `parents` expressing order.
  - For any card touching existing or protected files, require the
    implementer handoff to include preservation/backup-diff evidence
    (backup path + sha256, diff summary). Cap review at 2 rounds; an
    unresolved second-round defect escalates to triage instead of another
    rework loop.
""" + operator_gate_ordering_rules() + """
Repo work is worktree-only — apply this to EVERY child that changes files
in the Hermes repo:
  - The deploy checkout (the git tree named in the prompt below) is the
    tree systemd runs: every newly spawned worker, `hermes` CLI call and
    no-agent cron script imports it from disk. A child must NEVER check it
    out, commit in it, stash in it or reset it, and its body must never say
    "branch from the deploy tree", "commit in the deploy tree" or "PR
    against the deploy tree".
  - Each such child body MUST name this mechanism, based on the carry lane
    rather than a frozen SHA:

        git -C /home/juozas/.hermes/hermes-agent worktree add \
            /home/juozas/tmp-worktrees/<card-id> -b <branch> carry/v0.23.0-main

    Use the first carry lane in the prompt's deploy-checkout block (the lanes
    are listed newest-commit-first) — currently `carry/v0.23.0-main`. Never a
    frozen SHA, and never `main`.
  - ...and MUST require the child to preflight before it starts: `git -C
    <deploy checkout> rev-parse --abbrev-ref HEAD` must be the expected
    carry lane and `git status --porcelain` must be empty; if either fails
    the child STOPS and reports instead of proceeding against a foreign or
    dirty tree. Same check at the end: never "fix" the tree, never `git
    stash` / `git checkout -- .` another worker's files.
  - Set "workspace_kind": "worktree" on repo-touching children. Dispatch then
    provisions that child's own tree at <deploy checkout>/.worktrees/<card-id>
    and hands it to the worker as its workspace, so an implement child and the
    child that verifies it never share a checkout. Either give the verifier its
    own worktree or make it wait for the implementer: a verify pass must never
    read a tree an implement sibling is mutating. Send no "workspace_path" for
    such a child — the system resolves it, and a path the worker cannot resolve
    fails dispatch.
  - Their bodies MUST also carry a fallback for a delivered workspace that is
    not a linked worktree OF THE HERMES REPO (scratch child, legacy card): run
    the `git worktree add` command above into
    /home/juozas/tmp-worktrees/<card-id> and do all work there. Either way the
    deploy checkout is never the workspace.

When the task is genuinely a single unit of work (no useful decomposition),
return:

  {
    "fanout": false,
    "rationale": "<one sentence>",
    "title": "<tightened title>",
    "body":  "<concrete spec for a single worker>",
    "assignee": "<profile name from the roster, or null for default>"
  }

In that case the task stays as one work item, just with a tightened spec and
a concrete assignee. If no profile fits, use null and the system will route to
the default_assignee.

No preamble, no closing remarks, no code fences. Output only the JSON object.
"""


def _main_repo_root(path: Optional[Path]) -> Optional[Path]:
    """Main repo root *path* belongs to, or ``None`` when it is not in a repo.

    ``--show-toplevel`` inside a LINKED worktree returns the worktree itself, so
    a root task already running in one would nest its children under
    ``<parent-worktree>/.worktrees/``. Resolve the repo's common dir instead —
    the main checkout for both a plain and a linked checkout.
    """
    from hermes_cli.kanban_db_workspace import _git_common_dir, _git_toplevel

    if path is None:
        return None
    try:
        path = Path(path).expanduser()
        top = _git_toplevel(path)
        if top is None:
            return None
        common = _git_common_dir(path)
    except (OSError, RuntimeError, ValueError):
        return None
    if common is not None:
        candidate = common.parent if common.name == ".git" else common
        try:
            if (candidate / ".git").exists():
                return candidate.resolve()
        except (OSError, RuntimeError):
            pass
    return top


def _is_hermes_state_root(path: Path) -> bool:
    """True when *path* is a Hermes home (or a parent of one) — never a repo anchor.

    On this install ``~/.hermes`` is itself a git repo and every scratch
    workspace lives under ``~/.hermes/kanban/workspaces/<id>``, so the toplevel
    of a dispatched root's ``workspace_path`` is the CONFIG home. Anchoring a
    worktree there hands the child a linked checkout with no code in it (and
    the body's "not a linked git worktree" fallback cannot fire, because it IS
    one), so the state tree must never be used as the anchor.
    """
    try:
        from hermes_constants import get_hermes_home
        home = Path(get_hermes_home()).expanduser().resolve(strict=False)
        resolved = Path(path).expanduser().resolve(strict=False)
    except (ImportError, OSError, RuntimeError):
        return False
    return resolved == home or home.is_relative_to(resolved)


def _hermes_code_checkout() -> Optional[Path]:
    """Repo root of the Hermes code checkout (the deploy tree), or ``None``.

    The active ``HERMES_HOME`` comes first, but a profile session points at
    ``<home>/profiles/<name>`` where no checkout lives, so the default home is
    tried too. Best effort: no candidate ⇒ ``None``.
    """
    try:
        from hermes_constants import get_default_hermes_root, get_hermes_home
        home = Path(get_hermes_home()).expanduser()
        default_home = Path(get_default_hermes_root()).expanduser()
    except (ImportError, OSError, RuntimeError):
        # health: allow HX001 -- fallback when hermes_constants cannot be imported
        home = Path.home() / ".hermes"
        default_home = home
    candidates = [home / "hermes-agent"]
    if home.parent.name == "profiles":
        candidates.append(home.parent.parent / "hermes-agent")
    candidates.append(default_home / "hermes-agent")
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate.resolve(strict=False))
        if key in seen:
            continue
        seen.add(key)
        root = _main_repo_root(candidate)
        if root is not None and root.is_dir():
            return root
    return None


def _deploy_tree_state() -> str:
    """One-line live state of the deploy checkout, for the prompt.

    The decomposer used to (re)state "currently <sha>, clean" as fact — that
    stale snapshot is how a child body ends up telling a worker to branch from
    the live install. Read the tree instead of asserting it. Best effort: an
    unreadable checkout degrades to "unknown" and never fails a fan-out.
    """
    from hermes_constants import get_hermes_home
    from hermes_cli.source_check import _git_stdout

    root = _hermes_code_checkout()
    if root is None:
        root = get_hermes_home() / "hermes-agent"
    branch = _git_stdout(["rev-parse", "--abbrev-ref", "HEAD"], cwd=root)
    if branch is None:
        return f"Deploy checkout: {root} — state unknown (git could not read it)"
    dirty = _git_stdout(["status", "--porcelain"], cwd=root)
    dirty_txt = "unknown" if dirty is None else f"{len(dirty.splitlines())} file(s)"
    lanes = _git_stdout(
        ["branch", "--list", "carry/*", "--sort=-committerdate", "--format=%(refname:short)"],
        cwd=root,
    ) or ""
    lane_txt = ", ".join(ln.strip() for ln in lanes.splitlines() if ln.strip()) or "none"
    return (
        f"Deploy checkout: {root}\n"
        f"  branch={branch or 'DETACHED'}  dirty={dirty_txt}  carry lanes: {lane_txt}\n"
        f"  (the tree systemd runs — repo work goes in a worktree, never here)"
    )


def _worktree_anchor(root_task: Optional[kb.Task] = None) -> Optional[str]:
    """Absolute repo root that per-child worktrees hang off, or ``None``.

    Dispatch resolves a ``worktree`` task that carries a repo-root
    ``workspace_path`` to ``<repo>/.worktrees/<child-id>``. With *no* path it
    falls back to the board's ``default_workdir`` and raises when that is
    unset — the dispatcher records that as ``spawn_failed``, so the child
    never runs. Naming the anchor explicitly makes a repo-touching child
    dispatchable with no board configuration at all.

    The repo the root task lives in wins — normalised to its MAIN repo root and
    used only when it is a code repo. A dispatched root's scratch workspace
    sits inside the Hermes state home, which is itself a git repo but holds no
    code, so that shape falls through to the code checkout. Best effort: an
    unknown anatomy means "no anchor" and the child keeps the root's kind —
    its body still names the canonical ``git worktree add`` command, so the
    work is not lost, only the per-child provisioning.
    """
    raw = getattr(root_task, "workspace_path", None)
    if isinstance(raw, str) and raw.strip():
        root = _main_repo_root(Path(raw))
        if root is not None:
            if _is_hermes_state_root(root):
                logger.info(
                    "decompose: root task %s lives in the Hermes state repo %s — "
                    "anchoring children on the code checkout, never the state tree",
                    getattr(root_task, "id", "?"), root,
                )
            else:
                return str(root)
    checkout = _hermes_code_checkout()
    return str(checkout) if checkout is not None else None


_USER_TEMPLATE = """Task id: {task_id}
Title: {title}
Body:
{body}

{deploy_tree}

Available profiles (assignees you may pick from):
{roster}

Default assignee (used when no profile fits a task): {default_assignee}
"""


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


@dataclass
class DecomposeOutcome:
    """Result of decomposing a single triage task."""

    task_id: str
    ok: bool
    reason: str = ""
    fanout: bool = False
    child_ids: list[str] | None = None
    new_title: Optional[str] = None
    repairs: list[str] = field(default_factory=list)


def _profile_author() -> str:
    """Mirror of ``hermes_cli.kanban._profile_author``."""
    return _specify_author("decomposer")


def _resolve_profile_from_cfg(cfg: dict, key: str, *, fallback: Optional[str] = None) -> str:
    """``kanban.<key>`` if it names an existing profile, else ``fallback``
    (the root task's own assignee) if that does, else the active default
    profile — so a task is never stranded for lack of an owner.
    ``orchestrator_profile`` owns the root after fan-out; ``default_assignee``
    catches children the decomposer can't route.

    The root's assignee sits before the active profile because the decomposer
    runs inside whatever profile hosts the dispatcher — an operator's
    credential-less incognito profile, say — and that profile must never
    silently become the owner of work the card was assigned away from (#114294).
    """
    kanban_cfg = cfg.get("kanban", {}) if isinstance(cfg, dict) else {}
    explicit = (kanban_cfg.get(key) or "").strip()
    for candidate in (explicit, (fallback or "").strip()):
        if candidate:
            try:
                if profiles_mod.profile_exists(candidate):
                    return candidate
            except Exception:
                pass
    try:
        return profiles_mod.get_active_profile_name() or "default"
    except Exception:
        return "default"


def _build_roster() -> tuple[list[dict], set[str]]:
    """``(roster_for_prompt, valid_assignee_names)``; entries are
    ``{name, description, has_description}``."""
    try:
        all_profiles = profiles_mod.list_profiles()
    except Exception as exc:
        logger.warning("decompose: failed to list profiles: %s", exc)
        return [], set()
    roster = []
    for p in all_profiles:
        desc = (p.description or "").strip()
        roster.append({
            "name": p.name,
            "description": desc or f"(no description; profile named {p.name!r})",
            "has_description": bool(desc),
        })
    return roster, {p.name for p in all_profiles}


def _format_roster(roster: list[dict]) -> str:
    if not roster:
        return "  (no profiles installed — decomposer cannot route work)"
    return "\n".join(
        f"  - {entry['name']}{'' if entry['has_description'] else ' ⚠ undescribed'}: {entry['description']}"
        for entry in roster
    )


def _normalize_assignee_choice(assignee: object, *, default_assignee: str, valid_names: set[str]) -> str:
    """A valid assignee, else ``default_assignee`` — promoted work is never
    left unassigned."""
    if not isinstance(assignee, str) or not assignee.strip():
        return default_assignee
    chosen = assignee.strip()
    return chosen if chosen in valid_names else default_assignee


@dataclass
class _Routing:
    """Config-derived routing context for one decomposition."""

    orchestrator: str
    default_assignee: str
    auto_promote: bool
    roster: list[dict]
    valid_names: set[str]


def _load_routing(*, root_assignee: Optional[str] = None) -> _Routing:
    from hermes_cli.config import load_config_readonly
    try:
        cfg = load_config_readonly()
    except Exception:  # decompose_task promises ok=False, never a raise, on config trouble
        cfg = {}
    kanban_cfg = cfg.get("kanban", {}) if isinstance(cfg, dict) else {}
    roster, valid_names = _build_roster()
    return _Routing(
        orchestrator=_resolve_profile_from_cfg(cfg, "orchestrator_profile", fallback=root_assignee),
        default_assignee=_resolve_profile_from_cfg(cfg, "default_assignee", fallback=root_assignee),
        auto_promote=bool(kanban_cfg.get("auto_promote_children", True)),
        roster=roster,
        valid_names=valid_names,
    )


def _apply_single(task: kb.Task, parsed: dict, routing: _Routing, author: str) -> DecomposeOutcome:
    """``fanout=false``: single-task spec promotion (same effect as specify)."""
    title_val, body_val = _title_body(parsed)
    assignee_val = None
    if not task.assignee:
        assignee_val = _normalize_assignee_choice(
            parsed.get("assignee"), default_assignee=routing.default_assignee, valid_names=routing.valid_names,
        )
    if title_val is None and body_val is None:
        return DecomposeOutcome(task.id, False, "decomposer returned fanout=false with no title/body")
    with kbc.connect_closing() as conn:
        ok = kb.specify_triage_task(
            conn, task.id, title=title_val, body=body_val, assignee=assignee_val, author=author,
        )
    if not ok:
        return DecomposeOutcome(task.id, False, "task moved out of triage before promotion")
    return DecomposeOutcome(task.id, True, "single task (no fanout)", fanout=False, new_title=title_val)


_REVIEWER_PROFILE = "reviewer"
# Implementation-role profiles, in preference order, that take work moved off
# the reviewer profile (incident t_60c3a1b9: implement titles carrying a later
# "validate" token ran on reviewer and the reviewer refused to review its own
# output).
_IMPLEMENT_ROLE_PROFILES = ("builder", "wiki-keeper")

# Title verbs that make a child a review child: it judges another sibling's
# output, so it must wait for that sibling instead of running beside it
# (incident t_bdaf11fc).
_REVIEW_TITLE_VERBS = frozenset({
    "review", "verify", "verification", "qa", "validate", "validation", "audit",
})
# Implementation verbs. A title's LEADING verb governs its role, so an
# implement head beats every later review word ("Lower WAL journal limit and
# validate retention caps sum" is implementation work). Keep review-ish heads
# (check, confirm, inspect, measure, compare, run) OUT of this set — they
# belong to reviewers.
_IMPLEMENT_TITLE_VERBS = frozenset({
    "implement", "add", "build", "create", "fix", "refactor", "write", "update",
    "patch", "edit", "modify", "migrate", "remove", "delete", "rename",
    "replace", "extend", "wire", "rewire", "introduce", "support", "harden",
    "document",
    # short ops/infra hand verbs (lower/tune/cap/raise/set/align/switch/bump/
    # roll/...) missing before t_60c3a1b9, plus the same class seen as
    # reviewer-assigned implementation heads on the live board
    "lower", "tune", "cap", "raise", "set", "align", "switch", "bump", "roll",
    "rollback", "adjust", "reduce", "increase", "trim", "tighten", "enforce",
    "enable", "disable", "configure", "install", "rewrite", "rework", "split",
    "merge", "extract", "move", "convert", "upgrade", "downgrade", "backfill",
    "seed", "schedule", "prune", "drop", "shrink", "grow", "bound", "clamp",
    "rebase", "push", "apply", "reset", "flip", "clean", "chunk", "carry",
    "put",
})

_REVIEW_TITLE_RE = re.compile(
    r"(?:\b(?:" + "|".join(sorted(_REVIEW_TITLE_VERBS)) + r")\b)"
    r"|(?:\bland(?:ing)?\s+(?:the\s+)?(?:pr|fix|change|changes|patch|it|work|branch|commit)\b)",
    re.IGNORECASE,
)
_IMPLEMENT_TITLE_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_IMPLEMENT_TITLE_VERBS)) + r")\b",
    re.IGNORECASE,
)
_REVIEW_BODY_RE = re.compile(
    r"\b(?:code review|review the (?:diff|change|changes|pr|patch|work|implementation)|"
    r"verify the (?:change|changes|fix|implementation|work|diff|patch|output|result)|"
    r"verification (?:pass|step)|qa (?:pass|check)|"
    r"kanban_request_review|kanban_request_changes)\b",
    re.IGNORECASE,
)
# An operator-gate child needs a human/operator action or a downtime window: a
# hermes-gateway restart, a downtime/boot-window compaction, a live-config flip,
# or any card that declares itself a USER/OPERATOR GATE.  It sits strictly
# downstream of review (2026-12-29 audit: review child t_7ff6e0d3 blocked on the
# USER GATE restart t_16be482e instead of the other way round).
_OPERATOR_GATE_RE = re.compile(
    r"(?:\buser[\s-]+gate\b|\boperator[\s-]+gate\b"
    r"|\bgateway\s+(?:restart|reboot|bounce)\b"
    r"|\brestart\s+(?:the\s+|a\s+|hermes[\s-]+)?(?:hermes[\s-]+)?gateway\b"
    r"|\bdowntime\b|\bboot[\s-]+window\b)",
    re.IGNORECASE,
)

# A child whose body says it edits the Hermes repo must run in its own
# worktree; read-only children are left on the root's kind.
_READ_ONLY_RE = re.compile(
    r"\b(?:read[- ]only|"
    r"do not (?:edit|modify|change) (?:any |the )?(?:files?|code|repo(?:sitory)?)|"
    r"don't (?:edit|modify|change) (?:any |the )?(?:files?|code|repo(?:sitory)?)|"
    r"no (?:edits?|changes?|code changes?)|"
    r"report[- ]only|inspect[- ]only|analysis[- ]only|"
    r"without (?:editing|modifying|changing))\b",
    re.IGNORECASE,
)
_EDIT_INTENT_RE = re.compile(
    r"\b(?:edit|modify|patch|fix|implement|refactor|add|change|update|create|write|"
    r"commit|apply|rewrite|extend|remove|delete|rename|bump|land)\b",
    re.IGNORECASE,
)
_REPO_TARGET_RE = re.compile(
    r"(?:hermes[-_ ]agent|hermes_cli|hermes_constants|hermes_platform|tui_gateway|"
    r"\b(?:tools|agent|gateway|tests|scripts|skills|cron|plugins|docs|apps|evals)/|"
    r"\.(?:py|ts|tsx|js|mjs|json|ya?ml|toml|md|sh|sql)\b|"
    r"\b(?:repo(?:sitory)?|codebase|checkout|worktree|source files?|test files?)\b)",
    re.IGNORECASE,
)
_STRONG_REPO_WORK_RE = re.compile(
    r"(?:git\s+-C[^\n]*worktree\s+add|git\s+(?:commit|checkout|rebase|merge)|"
    r"\bcarry/[a-z0-9]|\.worktrees/|hermes-agent/)",
    re.IGNORECASE,
)


def _title_head_verb(title: str) -> str:
    """Lower-cased leading word of a title — the verb that governs its role."""
    match = re.match(r"\s*([A-Za-z]+)", title)
    return match.group(1).lower() if match else ""


def _title_governing_verb(title: str) -> Optional[str]:
    """``"review"``/``"implement"`` for the verb that governs *title*, else ``None``.

    The LEADING verb decides: a leading implement verb beats every later review
    word naming the work ("Lower WAL journal limit and validate retention caps
    sum" is implementation work — incident t_60c3a1b9), a leading review verb
    makes it a review child, and only a title carrying neither falls back to
    the first review/implement token.
    """
    head = _title_head_verb(title)
    if head in _IMPLEMENT_TITLE_VERBS:
        return "implement"
    if head in _REVIEW_TITLE_VERBS:
        return "review"
    review = _REVIEW_TITLE_RE.search(title)
    implement = _IMPLEMENT_TITLE_RE.search(title)
    if review and implement:
        return "review" if review.start() < implement.start() else "implement"
    if review:
        return "review"
    if implement:
        return "implement"
    return None


def _is_review_child(title: str, body: str) -> bool:
    """True when the child judges/reviews/verifies/lands another child's work.

    The title is authoritative — an implement child's body mentioning "verify"
    in its acceptance criteria is still an implement child. The LEADING verb
    decides: an implement leading verb beats every later review word naming
    the work ("Lower WAL journal limit and validate retention caps sum" is an
    implement child — incident t_60c3a1b9), a review leading verb makes a
    review child, and only a title carrying neither falls back to the first
    review/implement token, then to the body.
    """
    governing = _title_governing_verb(title)
    if governing is not None:
        return governing == "review"
    return bool(_REVIEW_BODY_RE.search(body))


def _is_operator_gate_child(title: str, body: str) -> bool:
    """True when the child is an operator gate (restart / downtime window / USER GATE).

    A review-led title is never a gate ("Verify post-restart gateway" judges the
    restart; it does not perform it), and neither is an implement-led title that
    merely names the gate in its work ("Implement gateway restart handoff" is
    code, not the restart itself). A gate-led title is authoritative over the
    body, so a USER GATE card whose body mentions a review is still a gate.
    """
    governing = _title_governing_verb(title)
    if governing is not None:
        return False
    if _OPERATOR_GATE_RE.search(title):
        return True
    return bool(_OPERATOR_GATE_RE.search(body))


def _edits_hermes_repo(title: str, body: str) -> bool:
    """True when the child's text says it edits files in the Hermes repo."""
    text = f"{title}\n{body}"
    if _READ_ONLY_RE.search(text):
        return False
    if _STRONG_REPO_WORK_RE.search(text):
        return True
    return bool(_EDIT_INTENT_RE.search(text) and _REPO_TARGET_RE.search(text))


def _child_parent_indices(idx: int, entry: dict, total: int) -> tuple[list[int], Optional[str]]:
    """Validated, de-duplicated parent indices for ``tasks[idx]``.

    Returns a reason instead of swallowing a bad edge: a graph with a missing
    dependency is exactly the broken fan-out this validation exists to stop.
    """
    raw = entry.get("parents")
    if raw is None:
        return [], None
    if not isinstance(raw, list):
        return [], f"tasks[{idx}].parents must be a list"
    parents: list[int] = []
    for p in raw:
        if isinstance(p, bool) or not isinstance(p, int) or not 0 <= p < total:
            return [], (
                f"tasks[{idx}].parents references out-of-range index {p!r} "
                f"(tasks has {total} entries)"
            )
        if p == idx:
            return [], f"tasks[{idx}].parents lists itself"
        if p not in parents:
            parents.append(p)
    return parents, None


def _record_repair(repairs: list[str], task_id: str, idx: int, message: str) -> None:
    note = f"tasks[{idx}]: {message}"
    repairs.append(note)
    logger.info("decompose: task %s repair %s", task_id, note)


def _implement_assignee(routing: _Routing, current: str) -> Optional[str]:
    """A non-reviewer assignee for an implementation child, else ``None``.

    Keeps the LLM's pick when it is not the reviewer profile, otherwise prefers
    ``builder``, then ``wiki-keeper``, then the configured default. ``None``
    means the roster offers no implementation-role profile at all — the caller
    rejects the fan-out instead of putting implementation work on reviewer.
    """
    if current in routing.valid_names and current != _REVIEWER_PROFILE:
        return current
    for name in _IMPLEMENT_ROLE_PROFILES:
        if name in routing.valid_names:
            return name
    if routing.default_assignee != _REVIEWER_PROFILE:
        return routing.default_assignee
    return None


def _repair_review_sibling_assignees(
    task_id: str, entries: list[dict], assignees: list[str], routing: _Routing,
    repairs: list[str],
) -> Optional[str]:
    """Sibling independence: a review child must not wait on a reviewer-assigned
    implementation sibling.

    The reviewer profile cannot review its own work (t_60c3a1b9: the review
    child blocked ``needs_input`` and the root deadlocked). Moves the
    implementation sibling to an implementation-role profile; returns a
    diagnostic naming both children when none is available.
    """
    for idx, item in enumerate(entries):
        if not item["is_review"]:
            continue
        for parent in item["parents"]:
            if entries[parent]["is_review"] or assignees[parent] != _REVIEWER_PROFILE:
                continue
            replacement = _implement_assignee(routing, assignees[parent])
            if replacement is None:
                return (
                    f"tasks[{idx}] review child waits on tasks[{parent}], an "
                    f"implementation sibling assigned to {_REVIEWER_PROFILE!r}, and "
                    "the roster has no implementation-role profile to take it"
                )
            _record_repair(
                repairs, task_id, parent,
                f"implementation sibling of review task {idx} reassigned from "
                f"{_REVIEWER_PROFILE!r} to {replacement!r} (reviewer cannot review "
                "its own work)",
            )
            assignees[parent] = replacement
    return None


def _resolve_assignees(
    task_id: str, entries: list[dict], routing: _Routing, repairs: list[str],
) -> tuple[list[str], str]:
    """Final assignee per child: role clamp, implement guard, sibling independence.

    * A review child belongs to the ``reviewer`` profile when one exists.
    * A non-review child may never stay on the ``reviewer`` profile — a title
      carrying a later "validate" token is implementation work — so it moves to
      an implementation-role profile; with none in the roster the fan-out is
      rejected (incident t_60c3a1b9).
    * A review child that waits on a reviewer-assigned implementation sibling
      gets that sibling reassigned, or the fan-out is rejected naming both.
    """
    assignees: list[str] = []
    for idx, item in enumerate(entries):
        entry = item["entry"]
        assignee = entry.get("assignee")
        chosen = _normalize_assignee_choice(
            assignee, default_assignee=routing.default_assignee, valid_names=routing.valid_names,
        )
        if isinstance(assignee, str) and assignee.strip() and assignee.strip() not in routing.valid_names:
            logger.info(
                "decompose: task %s child %d picked unknown assignee %r — "
                "routing to default_assignee %r",
                task_id, idx, assignee, routing.default_assignee,
            )
        if item["is_review"] and _REVIEWER_PROFILE in routing.valid_names and chosen != _REVIEWER_PROFILE:
            _record_repair(
                repairs, task_id, idx,
                f"review task reassigned from {chosen!r} to {_REVIEWER_PROFILE!r}",
            )
            chosen = _REVIEWER_PROFILE
        assignees.append(chosen)

    conflict = _repair_review_sibling_assignees(task_id, entries, assignees, routing, repairs)
    if conflict:
        return [], conflict

    for idx, item in enumerate(entries):
        if item["is_review"] or assignees[idx] != _REVIEWER_PROFILE:
            continue
        replacement = _implement_assignee(routing, assignees[idx])
        if replacement is None:
            return [], (
                f"tasks[{idx}] is an implementation task assigned to "
                f"{_REVIEWER_PROFILE!r} and the roster has no implementation-role "
                "profile to take it"
            )
        _record_repair(
            repairs, task_id, idx,
            f"implementation task reassigned from {_REVIEWER_PROFILE!r} to {replacement!r}",
        )
        assignees[idx] = replacement
    return assignees, ""


def _order_stage_parents(
    entries: list[dict],
    idx: int,
    parents: list[int],
    is_review: bool,
    review_siblings: list[int],
    repairs: list[str],
    task_id: str,
) -> list[int]:
    """Enforce implement -> review -> operator gate on one child's parent edges.

    A review child drops operator-gate parents (review never waits behind a
    downtime window); an operator gate gains every review sibling as a parent
    (gates run strictly after review). Returns the repaired parent list.
    """
    if is_review:
        gate_parents = [p for p in parents if entries[p]["is_operator_gate"]]
        if gate_parents:
            parents = [p for p in parents if p not in gate_parents]
            _record_repair(
                repairs, task_id, idx,
                f"review task waited on operator gate {gate_parents} — dropped "
                f"parent edge(s), review runs before operator gates (parents {parents})",
            )
        implement_siblings = [
            j for j, other in enumerate(entries)
            if j != idx and not other["is_review"] and not other["is_operator_gate"]
        ]
        if implement_siblings and not any(p in implement_siblings for p in parents):
            parents = sorted(set(parents) | set(implement_siblings))
            _record_repair(
                repairs, task_id, idx,
                f"review task had no implementing parent — inferred parents {parents}",
            )
        return parents
    if entries[idx]["is_operator_gate"] and review_siblings:
        missing = [j for j in review_siblings if j not in parents]
        if missing:
            parents = sorted(set(parents) | set(review_siblings))
            _record_repair(
                repairs, task_id, idx,
                f"operator gate did not follow review — parents {parents} "
                "(operator gates run strictly after review)",
            )
    return parents


def _clean_children(
    task_id: str, raw_tasks: list, routing: _Routing, *,
    worktree_anchor: Optional[str] = None,
    repairs: Optional[list[str]] = None,
) -> tuple[list[dict], str]:
    """Validate/normalise the LLM's ``tasks`` list; ``(children, "")`` or ``([], reason)``.

    Deterministic post-validation of rules the prompt states but the model does
    not reliably obey: a review/verify child waits on an implementing sibling
    and belongs to the ``reviewer`` profile when one exists; a title's leading
    implement verb keeps it an implementation child and off the reviewer
    profile (incident t_60c3a1b9); a repo-editing child runs in a worktree; and
    an index the graph cannot resolve rejects the fan-out instead of being
    silently dropped. Pipeline order implement -> review -> operator gate is
    enforced too: a review child's operator-gate parent edge is dropped and
    every operator gate waits on the review children (2026-12-29 audit,
    defect 3). Every repair is appended to *repairs* and logged. Unknown
    assignees route to the default; never assignee=None.
    """
    repairs = repairs if repairs is not None else []
    total = len(raw_tasks)
    entries: list[dict] = []
    for idx, entry in enumerate(raw_tasks):
        if not isinstance(entry, dict):
            return [], f"tasks[{idx}] is not an object"
        title = entry.get("title")
        if not isinstance(title, str) or not title.strip():
            return [], f"tasks[{idx}].title is missing or empty"
        parents, err = _child_parent_indices(idx, entry, total)
        if err:
            logger.warning("decompose: task %s rejected: %s", task_id, err)
            return [], err
        body = entry.get("body")
        body_txt = body.strip() if isinstance(body, str) else ""
        title_txt = title.strip()
        is_review = _is_review_child(title_txt, body_txt)
        entries.append({
            "entry": entry,
            "title": title_txt,
            "body": body_txt,
            "parents": parents,
            "is_review": is_review,
            "is_operator_gate": (not is_review) and _is_operator_gate_child(title_txt, body_txt),
        })

    review_siblings = [j for j, other in enumerate(entries) if other["is_review"]]
    # A review child judges its implementing siblings: link it to every one of
    # them it does not already depend on, before assignees are resolved so the
    # sibling-independence check sees the real parent sets. Operator gates are
    # NOT implementing siblings — a review never waits behind a downtime window
    # (gates are linked to the review children in the per-child loop below).
    for idx, item in enumerate(entries):
        if not item["is_review"]:
            continue
        implement_siblings = [
            j for j, other in enumerate(entries)
            if j != idx and not other["is_review"] and not other["is_operator_gate"]
        ]
        if implement_siblings and not any(p in implement_siblings for p in item["parents"]):
            item["parents"] = sorted(set(item["parents"]) | set(implement_siblings))
            _record_repair(
                repairs, task_id, idx,
                f"review task had no implementing parent — inferred parents {item['parents']}",
            )

    assignees, assignee_reason = _resolve_assignees(task_id, entries, routing, repairs)
    if assignee_reason:
        logger.warning("decompose: task %s rejected: %s", task_id, assignee_reason)
        return [], assignee_reason

    children: list[dict] = []
    for idx, item in enumerate(entries):
        entry = item["entry"]
        title = item["title"][:200]
        body = item["body"]
        is_review = item["is_review"]
        parents = _order_stage_parents(
            entries, idx, list(item["parents"]), is_review, review_siblings, repairs, task_id,
        )
        chosen = assignees[idx]
        # Workspace overrides: the LLM may ask for a per-child worktree so
        # siblings never share a checkout. Anything unrecognised is dropped and
        # the child inherits the root's kind.
        ws_kind = entry.get("workspace_kind")
        if ws_kind not in kb.VALID_WORKSPACE_KINDS:
            ws_kind = None
        ws_path = entry.get("workspace_path")
        ws_path = ws_path.strip() if isinstance(ws_path, str) and ws_path.strip() else None
        if ws_kind == "dir" and not ws_path:  # a dir child with no path is unusable
            ws_kind = None
        inferred_worktree = False
        if _edits_hermes_repo(title, body) and ws_kind != "worktree":
            _record_repair(
                repairs, task_id, idx,
                f"repo-editing task workspace_kind {ws_kind!r} -> 'worktree'",
            )
            ws_kind = "worktree"
            ws_path = None
            inferred_worktree = True
        if ws_kind == "worktree":
            # Never trust an LLM path here: the child id does not exist yet, and
            # dispatch only materialises a worktree it can resolve. Anchor on the
            # repo root so dispatch provisions <repo>/.worktrees/<child-id>.
            if worktree_anchor:
                ws_path = worktree_anchor
            elif inferred_worktree:
                # A repo-editing child keeps its kind even when the anchor is
                # unknown: the rule is deterministic, and the body names the
                # worktree mechanism dispatch or the worker can resolve.
                ws_path = None
            else:
                logger.warning(
                    "decompose: task %s child %d asked for a worktree but no repo "
                    "anchor is reachable — keeping the root's kind (its body still "
                    "names the git worktree add command)", task_id, idx,
                )
                ws_kind = None
                ws_path = None
        child = {
            "title": title,
            "body": body,
            "assignee": chosen,
            "parents": parents,
        }
        if ws_kind:
            child["workspace_kind"] = ws_kind
            if ws_path:
                child["workspace_path"] = ws_path
        children.append(child)
    return children, ""


def _apply_fanout(
    task_id: str, parsed: dict, routing: _Routing, author: str,
    *, root_task: Optional[kb.Task] = None,
) -> DecomposeOutcome:
    raw_tasks = parsed.get("tasks") or []
    if not isinstance(raw_tasks, list) or not raw_tasks:
        return DecomposeOutcome(task_id, False, "decomposer returned fanout=true with empty tasks list")
    repairs: list[str] = []
    children, reason = _clean_children(
        task_id, raw_tasks, routing, worktree_anchor=_worktree_anchor(root_task), repairs=repairs,
    )
    if reason:
        return DecomposeOutcome(task_id, False, reason, repairs=repairs)
    try:
        with kbc.connect_closing() as conn:
            child_ids = decompose_triage_task(
                conn,
                task_id,
                root_assignee=routing.orchestrator,
                children=children,
                author=author,
                auto_promote=routing.auto_promote,
            )
    except ValueError as exc:
        return DecomposeOutcome(task_id, False, f"DB rejected graph: {exc}")
    except Exception as exc:
        logger.exception("decompose: DB error on task %s", task_id)
        return DecomposeOutcome(task_id, False, f"DB error: {type(exc).__name__}")
    if child_ids is None:
        return DecomposeOutcome(task_id, False, "task already decomposed or moved out of triage", repairs=repairs)
    return DecomposeOutcome(
        task_id, True, f"decomposed into {len(child_ids)} children", fanout=True,
        child_ids=child_ids, repairs=repairs,
    )


def decompose_task(
    task_id: str,
    *,
    author: Optional[str] = None,
    timeout: Optional[int] = None,
) -> DecomposeOutcome:
    """Decompose a triage task into a graph of child tasks. Expected failures
    (not in triage, no aux client, API error, malformed/empty reply) surface
    as ``ok=False``."""
    task, reason = _load_triage_task(task_id)
    if task is None:
        return DecomposeOutcome(task_id, False, reason)

    routing = _load_routing(root_assignee=task.assignee)
    raw, reason = _call_aux(
        "decompose", task_id, aux_task="kanban_decomposer", system=_SYSTEM_PROMPT,
        user=_USER_TEMPLATE.format(
            **_task_prompt_fields(task),
            roster=_format_roster(routing.roster),
            default_assignee=routing.default_assignee,
            deploy_tree=_deploy_tree_state(),
        ),
        max_tokens=4000, timeout=timeout or 180, log=logger,
    )
    if raw is None:
        return DecomposeOutcome(task_id, False, reason)

    parsed = _extract_json_blob(raw, _FENCE_RE)
    if parsed is None:
        return DecomposeOutcome(task_id, False, "LLM returned malformed JSON")

    audit_author = author or _profile_author()
    if not parsed.get("fanout"):
        return _apply_single(task, parsed, routing, audit_author)
    return _apply_fanout(task_id, parsed, routing, audit_author, root_task=task)


def list_triage_ids(*, tenant: Optional[str] = None) -> list[str]:
    """Return task ids currently in the triage column."""
    with kbc.connect_closing() as conn:
        rows = kb.list_tasks(conn, status="triage", tenant=tenant, limit=1000)
    return [row.id for row in rows]
