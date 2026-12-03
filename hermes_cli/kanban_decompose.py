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
from dataclasses import dataclass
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
  - Use 2-6 tasks for normal work. Don't create 20 tiny tasks. Don't
    cram everything into 1 task.
  - Pick assignees from the roster by matching the task to the profile's
    DESCRIPTION (not just the name). When nothing matches well, use null
    and the system will route to the default_assignee.
  - Each child task body is what a fresh worker will read with no other
    context — be specific about goal, approach, and acceptance criteria.
    Never assert a machine fact the worker cannot re-check (a commit SHA,
    "the tree is clean"): name the command that reads it instead.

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
    except Exception:
        return None
    if common is not None:
        candidate = common.parent if common.name == ".git" else common
        try:
            if (candidate / ".git").exists():
                return candidate.resolve()
        except Exception:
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
    except Exception:
        return False
    return resolved == home or home.is_relative_to(resolved)


def _hermes_code_checkout() -> Optional[Path]:
    """Repo root of the Hermes code checkout (the deploy tree), or ``None``.

    The active ``HERMES_HOME`` comes first, but a profile session points at
    ``<home>/profiles/<name>`` where no checkout lives, so the default home is
    tried too. Best effort: no candidate ⇒ ``None``.
    """
    try:
        from hermes_constants import get_hermes_home
        home = Path(get_hermes_home()).expanduser()
    except Exception:
        home = Path.home() / ".hermes"
    candidates = [home / "hermes-agent"]
    if home.parent.name == "profiles":
        candidates.append(home.parent.parent / "hermes-agent")
    candidates.append(Path.home() / ".hermes" / "hermes-agent")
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
    falls back to the board's ``default_workdir``; when that is unset the
    resolver raises a card-shape error, which the dispatcher now parks as
    ``blocked``/``needs_input`` instead of a bare spawn failure (a card that
    never ran must not reach ``gave_up``). Naming the anchor explicitly makes a
    repo-touching child dispatchable with no board configuration at all.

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


def _clean_children(
    task_id: str, raw_tasks: list, routing: _Routing, *, worktree_anchor: Optional[str] = None,
) -> tuple[list[dict], str, list[tuple[int, str]]]:
    """Validate/normalise the LLM's ``tasks`` list.

    Returns ``(children, reason, declines)``; ``reason`` is ``""`` on success.
    ``declines`` carries ``(index, why)`` for a child that ASKED for a worktree
    the decomposer could not anchor — the child is still emitted with the root's
    kind, and the caller posts the reason on the created card. Unknown
    assignees route to the default; never assignee=None.
    """
    children: list[dict] = []
    declines: list[tuple[int, str]] = []
    for idx, entry in enumerate(raw_tasks):
        if not isinstance(entry, dict):
            return [], f"tasks[{idx}] is not an object", declines
        title = entry.get("title")
        if not isinstance(title, str) or not title.strip():
            return [], f"tasks[{idx}].title is missing or empty", declines
        body = entry.get("body")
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
        parents = entry.get("parents") or []
        if not isinstance(parents, list):
            parents = []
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
        if ws_kind == "worktree":
            # Never trust an LLM path here: the child id does not exist yet, and
            # dispatch only materialises a worktree it can resolve. Anchor on the
            # repo root so dispatch provisions <repo>/.worktrees/<child-id>.
            if worktree_anchor:
                ws_path = worktree_anchor
            else:
                why = (
                    "no repo anchor is reachable (the root card names no repo and "
                    "the Hermes code checkout is unknown)"
                )
                logger.warning(
                    "decompose: task %s child %d asked for a worktree but %s — "
                    "keeping the root's kind and noting it on the child",
                    task_id, idx, why,
                )
                declines.append((idx, why))
                ws_kind = None
                ws_path = None
        child = {
            "title": title.strip()[:200],
            "body": body.strip() if isinstance(body, str) else "",
            "assignee": chosen,
            # Drop non-int, out-of-range and self parent indices.
            "parents": [p for p in parents if isinstance(p, int) and 0 <= p < len(raw_tasks) and p != idx],
        }
        if ws_kind:
            child["workspace_kind"] = ws_kind
            if ws_path:
                child["workspace_path"] = ws_path
        children.append(child)
    return children, "", declines


def _validate_emitted_children(children: list[dict]) -> str:
    """Reject an emitted child list dispatch could not spawn.

    Returns ``""`` when every workspace shape is resolvable, else a describing
    reason. This is the emission-time gate: a ``worktree`` child must carry an
    absolute anchor path (dispatch turns it into ``<repo>/.worktrees/<child-id>``)
    and a ``dir`` child an absolute path. A bare ``worktree`` row is the exact
    shape that failed to spawn twice on 2026-12-02 and then recorded
    ``gave_up {failures: 2}`` — a card that never ran.
    """
    valid_kinds = set(kb.VALID_WORKSPACE_KINDS)
    for idx, child in enumerate(children):
        kind = child.get("workspace_kind")
        raw_path = child.get("workspace_path")
        path = raw_path.strip() if isinstance(raw_path, str) else ""
        if kind is not None and kind not in valid_kinds:
            return f"tasks[{idx}] has invalid workspace_kind {kind!r}"
        if kind in ("worktree", "dir") and not path:
            return (
                f"tasks[{idx}] requests workspace_kind={kind} with no resolvable "
                "workspace path; keep the root's workspace kind or name an absolute repo path"
            )
        if path and not Path(path).expanduser().is_absolute():
            return f"tasks[{idx}] workspace_path {path!r} is not absolute"
    return ""


def _post_emission_note(task_id: str, author: str, note: str) -> None:
    """Advisory board note; a comment failure must never lose the fan-out."""
    try:
        with kbc.connect_closing() as conn:
            kb.add_comment(conn, task_id, author, note)
    except Exception:
        logger.warning("decompose: could not post emission note on %s", task_id, exc_info=True)


def _apply_fanout(
    task_id: str, parsed: dict, routing: _Routing, author: str,
    *, root_task: Optional[kb.Task] = None,
) -> DecomposeOutcome:
    raw_tasks = parsed.get("tasks") or []
    if not isinstance(raw_tasks, list) or not raw_tasks:
        return DecomposeOutcome(task_id, False, "decomposer returned fanout=true with empty tasks list")
    children, reason, declines = _clean_children(
        task_id, raw_tasks, routing, worktree_anchor=_worktree_anchor(root_task),
    )
    if reason:
        return DecomposeOutcome(task_id, False, reason)
    gate_reason = _validate_emitted_children(children)
    if gate_reason:
        _post_emission_note(
            task_id, author,
            f"Decomposer emission rejected: {gate_reason}",
        )
        return DecomposeOutcome(task_id, False, f"emitted task list rejected: {gate_reason}")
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
        return DecomposeOutcome(task_id, False, "task already decomposed or moved out of triage")
    for idx, why in declines:
        if 0 <= idx < len(child_ids):
            _post_emission_note(
                child_ids[idx], author,
                "Decomposer declined the requested workspace_kind=worktree: "
                f"{why}. This card runs with the root card's workspace kind; create "
                "the per-card worktree before starting if it needs its own checkout.",
            )
    return DecomposeOutcome(
        task_id, True, f"decomposed into {len(child_ids)} children", fanout=True, child_ids=child_ids,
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
