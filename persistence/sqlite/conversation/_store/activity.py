"""Session activity stamps: the mid-turn heartbeat and the turn-end label clear.

Observation-only writes on the response-critical path (``touch_session_activity``) and its
turn-end counterpart (``clear_session_activity_labels``). A touch that cannot take the holder's
in-process writer mutex inside its sub-second budget is deferred to ``StoreHolder._pending_activity``
and applied inside the next write transaction, which drains pending stamps before its own callback;
clear's write therefore drains a deferred label first and then clears it. See
``persistence/sqlite/_state/activity.py`` for the deferral itself.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Optional

from session_rules.activity import ActivityProvenance, bound_activity_description, normalize_activity_provenance
from storage_errors import is_sqlite_lock_error

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.write import WriterMutexTimeout


def touch_session_activity(
    holder: StoreHolder, session_id: str, ts: Optional[float] = None, *, description: Optional[str] = None,
    provenance: Optional[ActivityProvenance | str] = None,
) -> None:
    """Stamp durable mid-turn activity (observation-only; rate-limited by the caller) so surfaces see
    activity before any message row lands. Never moves ``last_activity_at`` backwards.

    Called (rate-limited) from ``AIAgent._touch_activity`` so gateway/CLI surfaces and stall consumers
    observe API/tool/compaction activity even when no new message row has been written yet (#72016 /
    #72039).

    Waits at most the activity patience for the holder's writer mutex; a stamp still refused after
    that (the mutex is held by a long transcript/WAL write) is deferred and lands with the next
    write transaction instead of raising ``WriterMutexTimeout`` and spending a heartbeat — the
    heartbeat must not wait out a long writer or log a contention warning it would just retry.
    """
    if not session_id:
        return
    when = float(ts if ts is not None else time.time())
    label, source = bound_activity_description(description), normalize_activity_provenance(provenance).value
    try:
        holder._write_sql(
            "UPDATE sessions SET last_activity_at = ?, "
            "last_activity_description = ?, last_activity_provenance = ? "
            "WHERE id = ? AND (last_activity_at IS NULL OR last_activity_at < ?)",
            (when, label, source, session_id, when),
            patience_s=holder._ACTIVITY_WRITE_PATIENCE_S, warn_on_timeout=False,
        )
    except WriterMutexTimeout:
        holder._pending_activity.defer(session_id, when, label, source)
    except sqlite3.OperationalError as exc:
        if not is_sqlite_lock_error(exc):
            raise
        holder._pending_activity.defer(session_id, when, label, source)


def clear_session_activity_labels(holder: StoreHolder, session_id: str) -> None:
    """Clear activity labels after a turn (``last_activity_at`` is kept so idle / watchdog clocks stay
    continuous). A no-op clear skips the write transaction.

    Description and provenance are observation labels for *what was happening at* that timestamp during
    an active turn; once the turn is idle they must not keep advertising "compressing" / "executing
    tool" (#72039).
    Response-critical-path contract (#76354 review S1): runs in the turn's ``finally``; a no-op clear
    (labels already empty) skips the write transaction entirely, and a real clear uses the same short
    sub-second busy budget as :meth:`touch_session_activity` instead of the full routine write patience.
    A deferred touch stamp counts as labels to clear: the clear's write transaction drains it first
    (so the stamp's timestamp still lands) and then empties the labels.
    """
    if not session_id:
        return
    if not holder._pending_activity.has(session_id):
        try:
            row = holder._read_one(
                "SELECT last_activity_description, last_activity_provenance FROM sessions WHERE id = ?",
                (session_id,),
            )
        except sqlite3.Error:
            row = None
        if row is not None and not row[0] and (not row[1] or row[1] == ActivityProvenance.UNKNOWN.value):
            return
    holder._write_sql(
        "UPDATE sessions SET last_activity_description = ?, last_activity_provenance = ? WHERE id = ?",
        ("", ActivityProvenance.UNKNOWN.value, session_id), patience_s=holder._ACTIVITY_WRITE_PATIENCE_S,
    )
