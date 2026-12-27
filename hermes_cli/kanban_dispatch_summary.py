"""Reporting helpers for the kanban dispatcher tick (suppression summary, lane row query)."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Iterable, Optional

if TYPE_CHECKING:
    from hermes_cli.kanban_db_dispatch import DispatchResult


def describe_suppression(results: Iterable[Optional[DispatchResult]]) -> str:
    """One line naming why the tick(s) held ready work back, or ``""``.

    ``active_pr=1, recent_success=2, rate_limited=1, skipped_locked=1,
    memory_pressure=critical`` — the respawn-guard reasons counted per task
    plus the tick-level holds. Feeds the "dispatcher stuck" warnings of the
    CLI daemon and the embedded gateway dispatcher, which otherwise report a
    bare zero-spawn count while ``hermes kanban tail`` is the only place the
    guard reason is written (#111910).
    """
    counts: dict[str, int] = {}
    pressure: Optional[str] = None
    for res in results:
        if res is None:
            continue
        for _task_id, reason in res.respawn_guarded:
            counts[reason] = counts.get(reason, 0) + 1
        if res.deploy_tree_refused:
            counts["deploy_tree_refused"] = (
                counts.get("deploy_tree_refused", 0) + len(res.deploy_tree_refused)
            )
        if res.rate_limited:
            counts["rate_limited"] = counts.get("rate_limited", 0) + len(res.rate_limited)
        if res.skipped_locked:
            counts["skipped_locked"] = counts.get("skipped_locked", 0) + 1
        if res.memory_pressure:
            pressure = res.memory_pressure
    parts = [f"{k}={v}" for k, v in sorted(counts.items())]
    if pressure:
        parts.append(f"memory_pressure={pressure}")
    return ", ".join(parts)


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
