"""A claimed card's availability preflight: the Acer gate, then the SSH spawn preflight.

Kept out of ``kanban_db_dispatch`` so the dispatcher stays inside its code-health file cap. The
dispatcher passes its own ``ssh_preflight_gate`` binding in, so tests keep patching that seam on
the dispatcher module.
"""

from __future__ import annotations

from typing import Optional

from hermes_cli.kanban_acer_preflight import (
    ACER_GATE_ABORT,
    ACER_GATE_FALLBACK_LOCAL,
    AcerGateDecision,
    acer_preflight_gate,
    release_owned_lease,
)
from hermes_cli.kanban_ssh_preflight import SSH_FALLBACK_LOCAL


def run_spawn_preflight(
    conn,
    task,
    workspace,
    result,
    *,
    board,
    failure_limit,
    spawn_fn,
    ssh_gate,
) -> Optional[AcerGateDecision]:
    """Acer availability preflight, then the SSH spawn preflight for one claimed task.

    ``None`` means the spawn was refused and a failure was already booked; otherwise the
    returned gate carries any keep-awake lease acquired for the spawn.
    """
    acer = acer_preflight_gate(
        conn, task, workspace, result, board=board, failure_limit=failure_limit, spawn_fn=spawn_fn,
    )
    if acer.action == ACER_GATE_ABORT:
        return None
    if acer.action == ACER_GATE_FALLBACK_LOCAL:
        return acer
    ssh_decision = ssh_gate(
        conn, task, workspace, result, board=board, failure_limit=failure_limit, spawn_fn=spawn_fn,
    )
    if ssh_decision is None:
        release_owned_lease(acer.lease)
        return None
    if ssh_decision == SSH_FALLBACK_LOCAL:
        release_owned_lease(acer.lease)
    return acer
