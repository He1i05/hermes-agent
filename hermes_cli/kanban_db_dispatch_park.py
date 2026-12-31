"""Pre-spawn park gates for the dispatcher: the deploy-tree precondition and a branch held elsewhere.

Split out of ``hermes_cli.kanban_db_dispatch`` so the dispatcher root stays under its FILE_LINES
cap (the worktree-reuse fix added a second park gate beside the deploy-tree one). Both gates
book a claimed-but-unspawned card as ``infrastructure`` — no retry budget spent, never a
``gave_up`` — and park it ``needs_input``. Origin-resident helpers are reached late-bound via
``_kbd`` so monkeypatching ``kanban_db_dispatch.<name>`` keeps working; ``kanban_db_dispatch``
re-imports the names at the bottom of the module.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Task
    from hermes_cli.kanban_db_dispatch import DispatchResult


def _apply_deploy_tree_gate(
    conn: sqlite3.Connection, claimed: Task, workspace: Path, result: DispatchResult, *,
    lane: str, failure_limit: int,
) -> bool:
    """Deploy-tree precondition: a card that can write to the install tree systemd
    runs must not spawn while that tree is off-lane or dirty — the worker would
    serve unreviewed WIP to every newly spawned process (incident 2026-11-10).
    A refusal is booked ``infrastructure`` so the card keeps its retry budget
    (the cause is the host's tree, not the card) and blocked ``needs_input`` so
    only a human clears it, after restoring the checkout. The escape hatch
    covers a repair card: it logs which tree state it overrode.

    Returns True when the spawn may proceed.
    """
    deploy_reason = _kbdt.deploy_tree_precondition(claimed, str(workspace), retries=2)
    deploy_bypass = (
        _kbdt.deploy_tree_bypass(claimed, str(workspace), reason=deploy_reason)
        if deploy_reason is not None else None
    )
    if deploy_bypass is not None:
        with _kb.write_txn(conn):
            _kb._append_event(conn, claimed.id, "deploy_tree_bypassed", deploy_bypass)
        _kb._log.warning(
            "kanban dispatcher: deploy-tree precondition BYPASSED for %s (%s overrides %s)",
            claimed.id, deploy_bypass.get("via"), deploy_reason,
        )
        return True
    if deploy_reason is None:
        return True
    _kb._log.warning(
        "kanban dispatcher: refusing to spawn %s: %s", claimed.id, deploy_reason,
    )
    _kbd._record_task_failure(
        conn, claimed.id, deploy_reason,
        outcome="spawn_failed", failure_limit=failure_limit,
        release_claim=True, end_run=True, infrastructure=True,
    )
    result.deploy_tree_refused.append((claimed.id, deploy_reason))
    if _kbdt.deploy_tree_reason_is_transient(deploy_reason):
        # The probe could not READ the tree — that is a host condition, not evidence the card
        # may not spawn. Book it infrastructure (no retry budget spent) and leave the card
        # retryable: `check_respawn_guard` re-spaces it. A sticky `needs_input` here parked a
        # scratch-only card for 16 s of host load (t_73238712) and stayed until a human looked.
        _kb._log.warning(
            "kanban dispatcher: deploy-tree probe unreadable for %s; leaving it retryable",
            claimed.id,
        )
        return False
    if lane == "review":
        # A reviewer run's retry phase is `review`, which block_task only
        # leaves alone; park it in `ready` so the sticky block lands here too.
        with _kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'ready' WHERE id = ? AND status = 'review'",
                (claimed.id,),
            )
    _kb.block_task(
        conn, claimed.id,
        reason=(
            f"{deploy_reason}; restore the deploy checkout to the newest carry/* "
            "lane with an empty porcelain before unblocking"
        ),
        kind="needs_input",
    )
    return False


def _park_checked_out_worktree(
    conn: sqlite3.Connection, claimed: Task, exc: Exception, result: DispatchResult, *,
    lane: str, failure_limit: int,
) -> bool:
    """Park a card whose worktree branch another owner holds — without spending its budget.

    ``worktree_branch_checked_out`` is board/host state, not a card defect: the branch is
    checked out in someone else's tree (a directory not named for this card, a checkout a live
    Hermes session locks, or one another live task records as its workspace), so the dispatcher
    must not hand that tree to this card's worker. Booking the run ``infrastructure`` keeps
    ``consecutive_failures`` untouched — two budgeted ``spawn_failed`` runs on this condition
    burned ``t_0d7cad9e`` to ``gave_up`` with its review never run — and the sticky
    ``needs_input`` block puts the exact path in front of a human. Always False (no spawn).
    """
    reason = str(exc)
    _kb._log.warning("kanban dispatcher: parking %s: %s", claimed.id, reason)
    _kbd._record_task_failure(
        conn, claimed.id, reason,
        outcome="spawn_failed", failure_limit=failure_limit,
        release_claim=True, end_run=True, infrastructure=True,
    )
    result.worktree_checked_out.append((claimed.id, reason))
    if lane == "review":
        # A reviewer run's retry phase is `review`, which block_task leaves alone; park it in
        # `ready` so the sticky block lands here too (same idiom as the deploy-tree gate).
        with _kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'ready' WHERE id = ? AND status = 'review'",
                (claimed.id,),
            )
    _kb.block_task(
        conn, claimed.id,
        reason=(
            f"{reason}; the branch belongs to another owner — move/unlock that checkout, or "
            "point this card's workspace_path at its own worktree, then unblock"
        ),
        kind="needs_input",
    )
    return False


# Late-bound origin namespaces (see module docstring); imported LAST so both modules are
# fully populated before this module binds them.
import hermes_cli.kanban_db as _kb
import hermes_cli.kanban_db_deploy_tree as _kbdt
import hermes_cli.kanban_db_dispatch as _kbd
