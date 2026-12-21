"""Abandon: archive a task WITH a reason, cascading to its infrastructure frontier.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound via ``_kb``
(import-cycle breaking) so monkeypatching ``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from typing import Optional

# --- abandon (archive WITH a reason, cascading to the infra frontier) -------

#: A forced abandon can bury work that actually failed, so it must be deliberate:
#: the reason is the audit record, and a three-word reason is not one.
ABANDON_FORCE_MIN_REASON = 20


@dataclass
class AbandonResult:
    """Outcome of :func:`abandon_task` (one object for CLI, dashboard and tests)."""

    ok: bool
    root_id: str
    reason: str
    forced: bool = False
    dry_run: bool = False
    already_abandoned: bool = False
    archived: list[str] = field(default_factory=list)
    left_in_place: list[dict] = field(default_factory=list)
    already_terminal: list[str] = field(default_factory=list)
    overridden_safeguards: list[str] = field(default_factory=list)
    raced: list[str] = field(default_factory=list)
    reaped_workspace: dict[str, str] = field(default_factory=dict)
    would_reap: dict[str, str] = field(default_factory=dict)
    blocked_by: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok, "root_id": self.root_id, "reason": self.reason,
            "forced": self.forced, "dry_run": self.dry_run,
            "already_abandoned": self.already_abandoned,
            # The kernel's own verdict on the plan: the 409 payload hands the UI a
            # disabled button with the reason instead of an error to decode.
            "eligible": not self.blocked_by and not self.errors,
            "archived": list(self.archived), "left_in_place": list(self.left_in_place),
            "already_terminal": list(self.already_terminal),
            "overridden_safeguards": list(self.overridden_safeguards),
            "raced": list(self.raced), "reaped_workspace": dict(self.reaped_workspace),
            "would_reap": dict(self.would_reap), "blocked_by": list(self.blocked_by),
            "errors": list(self.errors),
        }


def _archive_abandoned_card(
    conn: sqlite3.Connection, card_id: str, *, reason: str, operator: Optional[str],
    now: int, event_payload: dict, signal_fn=None, expected_status: Optional[str] = None,
) -> tuple[str, Optional[int]]:
    """Archive ONE card with abandon provenance; returns ``(state, run_id)``.

    ``state`` is ``archived`` / ``already_archived`` / ``raced`` / ``missing``.

    Two guards, both inside the write transaction (design D3):

    * ``status != 'archived'`` — a concurrent second abandon (or a human archiving
      mid-cascade) skips instead of double-writing an event;
    * ``status = <expected_status>`` — the status the PLAN saw. A card that moved
      between plan and write (a dispatcher claim turning ``blocked`` into
      ``running`` is the real case) loses the CAS and is reported ``raced``: no
      status write, no ``abandoned`` event, no worker termination. Without this
      guard the verb would archive — and kill — a card that started working after
      the operator read the plan.
    """
    prev_pid = prev_lock = prev_started = None
    was_running = False
    with _kb.write_txn(conn):
        row = conn.execute(
            "SELECT status, claim_lock, worker_pid, worker_started_at FROM tasks WHERE id = ?",
            (card_id,),
        ).fetchone()
        if row is None:
            return "missing", None
        if row["status"] == "archived":
            return "already_archived", None
        if expected_status is not None and row["status"] != expected_status:
            return "raced", None
        was_running = row["status"] == "running"
        prev_pid, prev_lock, prev_started = (
            row["worker_pid"], row["claim_lock"], row["worker_started_at"])
        sql = (
            "UPDATE tasks SET status = 'archived', abandon_reason = ?, abandoned_at = ?, "
            "abandoned_by = ?, claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, "
            "worker_started_at = NULL WHERE id = ? AND status != 'archived'"
        )
        params: list = [reason, now, operator, card_id]
        if expected_status is not None and expected_status != "archived":
            sql += " AND status = ?"
            params.append(expected_status)
        cur = conn.execute(sql, tuple(params))
        if cur.rowcount != 1:
            return "raced", None
        run_id = _kb._end_run(
            conn, card_id, outcome="reclaimed", status="reclaimed",
            summary="task abandoned by operator",
        )
        _kb._append_event(conn, card_id, "abandoned", event_payload, run_id=run_id)
    if was_running:
        # A forced close of a live worker must actually stop it (#76196), exactly
        # as ``archive_task`` does; the termination lands as its own event so the
        # ``abandoned`` record stays atomic with the status flip.
        termination = _kb._terminate_reclaimed_worker(
            prev_pid, prev_lock, signal_fn=signal_fn, started_at=prev_started)
        with _kb.write_txn(conn):
            _kb._append_event(conn, card_id, "archive_worker_termination", termination, run_id=run_id)
    return "archived", run_id


def _abandon_reason_error(reason_text: str, force: bool) -> Optional[str]:
    """The refusal message for an unusable abandon reason, or ``None`` when it is valid."""
    if not reason_text:
        return "a reason is required: abandon archives work, so the board must carry why"
    if force and len(reason_text) < ABANDON_FORCE_MIN_REASON:
        return (
            f"--force needs a reason of at least {ABANDON_FORCE_MIN_REASON} characters "
            f"(got {len(reason_text)})"
        )
    return None


def abandon_task(
    conn: sqlite3.Connection, task_id: str, *, reason: str,
    operator: Optional[str] = None, force: bool = False, keep_children: bool = False,
    dry_run: bool = False, signal_fn=None,
) -> AbandonResult:
    """Archive ``task_id`` WITH a reason, cascading to its infrastructure frontier.

    The operator escape hatch for a fan-in root whose children died of the HOST:
    ``complete_task`` refuses until every child is terminal, and ``archive_task``
    carries no reason, no cascade, no classification and no audit. This verb:

    * archives the root and every non-terminal descendant whose ``failure_class``
      is ``infrastructure`` (host-caused), writing ``abandon_reason`` /
      ``abandoned_at`` / ``abandoned_by`` and an ``abandoned`` event per card;
    * leaves every other descendant BYTE-IDENTICAL (no status write at all) and
      names it in ``left_in_place`` with its class — a card-class or unclassified
      failure is never silently buried;
    * never writes to a ``done``/``archived`` card;
    * is idempotent: a second run over an abandoned tree writes nothing;
    * refuses ``review`` and live-``running`` descendants unless ``force``, and
      then records the overridden safeguard ids;
    * refuses when the CARD ITSELF — root or leaf — is the thing that failed:
      its own newest booking being card-class blocks with ``card_class_root``
      (and an unreadable one with ``unclassified_root``), so a host-flavoured
      reason can never bury genuinely failed work;
    * ``dry_run=True`` computes and prints the plan and writes NOTHING.

    The plan itself is :func:`hermes_cli.kanban_explain.abandon_plan` — the same
    function that renders ``explain.abandon`` — so the badge and the gate cannot
    disagree about what is abandonable.
    """
    from hermes_cli import kanban_explain as ke
    from hermes_cli import kanban_failure_class as fc

    reason_text = (reason or "").strip()
    result = AbandonResult(
        ok=False, root_id=task_id, reason=reason_text,
        forced=bool(force), dry_run=bool(dry_run),
    )
    reason_error = _abandon_reason_error(reason_text, force)
    if reason_error is not None:
        result.errors.append(reason_error)
        return result

    now = int(time.time())
    ids = [task_id] + fc.subtree_ids(conn, task_id)
    tasks = ke._load_tasks(conn, ids)
    plan = ke.abandon_plan(
        task_id, tasks=tasks, runs=ke._load_runs(conn, ids),
        children=ke._load_children(conn, ids), now=now,
    )
    if plan["root_status"] == "missing":
        result.errors.append(f"no such task on this board: {task_id}")
        return result

    descendants = plan["descendants"]
    result.already_terminal = list(plan["already_terminal"])
    open_desc = [d for d in descendants if d["status"] not in fc.TERMINAL_STATUSES]

    if plan["root_status"] == "archived" and not open_desc:
        result.ok = True
        result.already_abandoned = True
        return result

    if keep_children:
        targets: list[str] = []
    elif force:
        targets = [d["id"] for d in open_desc]
        result.overridden_safeguards = list(plan["blocked_by"])
    else:
        targets = [d["id"] for d in open_desc if d["failure_class"] == fc.FAILURE_INFRA]

    if not keep_children:
        result.left_in_place = [
            {
                "id": d["id"], "status": d["status"],
                "failure_class": d["failure_class"],
                "reason": fc.explain_reason(d["status"], d["failure_class"], None),
            }
            for d in open_desc if d["id"] not in targets
        ]

    if plan["blocked_by"] and not force:
        result.blocked_by = list(plan["blocked_by"])
        return result

    if plan["root_status"] == "archived":
        # Root already archived but a branch is still open: nothing to cascade from.
        result.blocked_by = ["already_archived"]
        return result

    for cid in [task_id, *targets]:
        row = tasks.get(cid) or {}
        kind, path = row.get("workspace_kind"), row.get("workspace_path")
        if path and kind in ("scratch", "worktree"):
            result.would_reap[cid] = path

    if dry_run:
        result.ok = True
        result.archived = [task_id, *targets]
        return result

    manifest = {
        "root_id": task_id,
        "reason": reason_text,
        "operator": operator,
        "forced": bool(force),
        "keep_children": bool(keep_children),
        "scope": [task_id, *targets],
        # Each left-in-place card carries its CLASS, not just its id: D3 wants the
        # audit trail to be enough to reconstruct *why* the verb stopped there
        # (``card``: genuinely failed work; None: unreadable failure, fail closed).
        "left_in_place": [dict(entry) for entry in result.left_in_place],
        "already_terminal": list(result.already_terminal),
        "overridden_safeguards": list(result.overridden_safeguards),
        "root_failure_class": plan.get("root_failure_class"),
    }
    # The status the PLAN saw, per card: the write CAS re-validates it so a card
    # that moved between plan and write is reported ``raced`` instead of archived.
    planned_status = {d["id"]: d["status"] for d in descendants}
    # Descendants first, root last: the root's event then enumerates a cascade that
    # has already committed, and every archived child has no open child left by the
    # time the reap pass runs.
    for cid in targets:
        state, _ = _archive_abandoned_card(
            conn, cid, reason=reason_text, operator=operator, now=now, signal_fn=signal_fn,
            expected_status=planned_status.get(cid),
            event_payload={"via": "abandon", "root_id": task_id, "reason": reason_text,
                           "failure_class": fc.FAILURE_INFRA},
        )
        if state == "archived":
            result.archived.append(cid)
        elif state == "raced":
            result.raced.append(cid)
    state, _ = _archive_abandoned_card(
        conn, task_id, reason=reason_text, operator=operator, now=now, signal_fn=signal_fn,
        expected_status=plan["root_status"],
        event_payload={"via": "abandon", **manifest},
    )
    if state == "archived":
        result.archived.insert(0, task_id)
    elif state == "raced":
        result.raced.append(task_id)

    if not result.archived:
        result.errors.append("nothing was archived (every card lost its CAS or was already archived)")
        return result

    # Grandchildren of the abandoned frontier promote normally, once.
    _kb.recompute_ready(conn)

    # Reap AFTER the commits (never hold the write lock for file I/O), recording
    # what was ACTUALLY removed — ``_cleanup_workspace`` is best-effort and defers
    # a worktree that still holds unprovable work. Deepest-first: a card's cleanup
    # also cascades to the cards that fan in on it, so iterating the other way
    # would let the root's cascade reap a child's workspace before the child's own
    # turn and lose the attribution.
    path_owner = {
        str(row.get("workspace_path")): cid
        for cid, row in tasks.items()
        if row.get("workspace_path")
    }
    for cid in reversed(result.archived):
        reaped = _kb._cleanup_workspace(conn, cid)
        if not reaped:
            continue
        owner = path_owner.get(reaped, cid)
        result.reaped_workspace[owner] = reaped
        with _kb.write_txn(conn):
            _kb._append_event(
                conn, owner, "abandon_workspace_reaped",
                {"root_id": task_id, "reaped_workspace": reaped},
            )
    result.ok = True
    return result




# Late-bound origin namespace (see module docstring); imported LAST so kanban_db is fully
# populated before this module binds it.
import hermes_cli.kanban_db as _kb
