"""Retention + garbage collection sweeps over kanban task events and worker logs.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound via ``_kb``
(import-cycle breaking) so monkeypatching ``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Optional

from utils import unlink_files_older_than

# --- Retention + garbage collection ---

def _retention_seconds(older_than_seconds: int) -> int:
    """Normalise a gc retention window, rejecting negatives.

    Shared by both gc sweeps: a negative window puts the cutoff in the future,
    so "older than cutoff" would match every row / file instead of none —
    refuse before any sweep runs.
    """
    older_than_seconds = int(older_than_seconds)
    if older_than_seconds < 0:
        raise ValueError(
            f"older_than_seconds must be >= 0, got {older_than_seconds!r}: "
            "a negative retention selects everything."
        )
    return older_than_seconds


_GC_EVENTS_WHERE = (
    "created_at < ? AND kind != 'decomposed' AND task_id IN "
    "(SELECT id FROM tasks WHERE status IN ('done', 'archived'))"
)


def gc_events(conn: sqlite3.Connection, *, older_than_seconds: int = 30 * 24 * 3600,
              dry_run: bool = False) -> int:
    """Prune old done/archived events, retaining decomposition identity until task deletion.

    ``older_than_seconds=0`` means everything older than now; the CLI maps
    ``--event-retention-days 0`` to "disabled" before calling this.
    ``dry_run=True`` runs the identical predicate as a COUNT and writes nothing.
    """
    cutoff = int(time.time()) - _retention_seconds(older_than_seconds)
    if dry_run:
        return int(conn.execute(
            f"SELECT count(*) FROM task_events WHERE {_GC_EVENTS_WHERE}", (cutoff,)
        ).fetchone()[0])
    with _kb.write_txn(conn):
        cur = conn.execute(
            f"DELETE FROM task_events WHERE {_GC_EVENTS_WHERE}", (cutoff,),
        )
    return int(cur.rowcount or 0)


def gc_worker_logs(*, older_than_seconds: int = 30 * 24 * 3600, board: Optional[str] = None,
                   dry_run: bool = False) -> int:
    """Delete worker log files older than the cutoff on one board; returns the count.

    ``older_than_seconds=0`` means everything older than now; the CLI maps
    ``--log-retention-days 0`` to "disabled" before calling this.
    ``dry_run=True`` counts the files the sweep would unlink and deletes nothing.
    """
    older_than_seconds = _retention_seconds(older_than_seconds)
    log_dir = _kb.worker_logs_dir(board=board)
    if not log_dir.exists():
        return 0
    if dry_run:
        cutoff = time.time() - older_than_seconds
        planned = 0
        for path in log_dir.glob("*"):
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    planned += 1
            except OSError:  # unreadable entry: the real sweep would skip it too
                continue
        return planned
    return unlink_files_older_than(log_dir, "*", older_than_seconds)




# Late-bound origin namespace (see module docstring); imported LAST so kanban_db is fully
# populated before this module binds it.
import hermes_cli.kanban_db as _kb
