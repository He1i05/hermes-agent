"""Dispatcher tick helper queries (lane row query and default-assignee resolution)."""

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
