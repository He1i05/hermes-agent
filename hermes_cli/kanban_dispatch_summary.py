"""Dispatcher tick helpers (lane rows, default-assignee resolution and the reclaim phase)."""

from __future__ import annotations

import sqlite3
from typing import Optional


def lane_rows(conn: sqlite3.Connection, status: str) -> list[sqlite3.Row]:
    """Unclaimed rows of one lane in dispatch order."""
    return conn.execute(
        "SELECT id, assignee FROM tasks "
        f"WHERE status = '{status}' AND claim_lock IS NULL "
        "ORDER BY priority DESC, created_at ASC"
    ).fetchall()


def resolve_default_assignee(default_assignee: Optional[str], profile_exists) -> Optional[str]:
    """``kanban.default_assignee`` when it names a real profile this home may claim.

    ``kanban.dispatch_profiles`` gated (same predicate as the spawn gate); otherwise ``None`` so an
    unassigned shared-board card is never written to.  Profiles unimportable: trust the config if
    no allowlist is set (the downstream check still buckets a missing profile as nonspawnable),
    else ``None`` — the fail-closed gate claims nothing (#147531).
    """
    name = (default_assignee or "").strip() or None
    if name and profile_exists is not None and not profile_exists(name):
        return None
    return name


def run_reclaim_phase(
    conn: sqlite3.Connection,
    result,
    *,
    stale_timeout_seconds: int,
    failure_limit: int,
    reconcile_orphans: bool,
    board: Optional[str] = None,
    overflow_cfg=None,
) -> None:
    """Reclaim stale/orphaned/crashed/timed-out running tasks, then promote.

    Lives beside the other dispatcher tick helpers; the dispatcher functions are reached
    late-bound so monkeypatching ``kanban_db_dispatch.<name>`` keeps working.
    """
    from hermes_cli import kanban_db as _kb
    from hermes_cli import kanban_db_dispatch as _kbd
    from hermes_cli.kanban_acer_overflow import sweep_acer_leases

    _kbd.reap_worker_zombies()
    result.reaped_terminal_workers = _kbd.reap_terminal_workers(conn)
    result.reclaimed = _kb.release_stale_claims(conn, failure_limit=failure_limit)
    if reconcile_orphans:
        result.reconciled_orphans = _kbd.reconcile_orphaned_running(conn)
    result.stale = _kbd.detect_stale_running(conn, stale_timeout_seconds=stale_timeout_seconds)
    result.crashed = _kbd.detect_crashed_workers(conn, board=board)
    # Side-channel attributes (see detect_crashed_workers); rate-limited tasks
    # went back to ``ready`` and the respawn guard defers them until quota clears.
    result.auto_blocked.extend(getattr(_kbd.detect_crashed_workers, "_last_auto_blocked", []))
    result.rate_limited.extend(getattr(_kbd.detect_crashed_workers, "_last_rate_limited", []))
    result.work_present.extend(getattr(_kbd.detect_crashed_workers, "_last_work_present", []))
    result.infrastructure_crashed.extend(
        getattr(_kbd.detect_crashed_workers, "_last_infrastructure", [])
    )
    result.infrastructure_burst.update(
        getattr(_kbd.detect_crashed_workers, "_last_infrastructure_burst", {})
    )
    result.timed_out = _kbd.enforce_max_runtime(conn)
    if overflow_cfg is not None:
        # Admission leases whose card left ``running`` (or moved runs) are released here, before
        # promotion: the next spawn of the same card can take the exclusive Acer lock again.
        sweep_acer_leases(conn, overflow_cfg)
    result.promoted = _kb.recompute_ready(conn, failure_limit=failure_limit)
