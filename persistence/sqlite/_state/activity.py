"""Observation-only session-activity stamps deferred off the writer mutex.

``sessions.touch_activity`` is a 60 s heartbeat on the agent's response path that may wait at most
the sub-second activity patience (``_ACTIVITY_WRITE_PATIENCE_S``) for the holder's in-process
writer mutex. A holder busy behind a long write callback (transcript append, model-config patch, a
WAL checkpoint fsync on a 1 GB store) refused that waiter: 20 of 23 in-process ``writer mutex
unavailable`` WARNINGs on 2026-12-21 were this heartbeat, and the stamp was lost.

A stamp that cannot take the mutex inside its budget is kept here instead — newest ``when`` per
session wins, matching the SQL ``last_activity_at < when`` guard — and applied by the next write
transaction, which drains the pending map right after ``BEGIN IMMEDIATE`` (before its own callback,
so ``clear_activity_labels`` drains a deferred label and then clears it). The caller neither waits
for the mutex nor raises: the stamp is observation-only, and a deferred stamp is strictly better
than the refused, lost one it replaces. A rolled-back transaction hands its drained stamps back.
"""

from __future__ import annotations

import threading

#: ``(when, bounded description, provenance value)`` for one session.
ActivityStamp = tuple[float, str, str]

_UPDATE_SQL = (
    "UPDATE sessions SET last_activity_at = ?, "
    "last_activity_description = ?, last_activity_provenance = ? "
    "WHERE id = ? AND (last_activity_at IS NULL OR last_activity_at < ?)"
)


class PendingActivity:
    """Thread-safe map of deferred activity stamps, drained inside the next writer transaction."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, ActivityStamp] = {}

    def __bool__(self) -> bool:
        return bool(self._pending)

    def defer(self, session_id: str, when: float, description: str, provenance: str) -> None:
        """Keep ``when``'s stamp for ``session_id`` unless a newer deferred stamp already is."""
        with self._lock:
            current = self._pending.get(session_id)
            if current is None or when > current[0]:
                self._pending[session_id] = (when, description, provenance)

    def has(self, session_id: str) -> bool:
        """Whether ``session_id`` has a deferred stamp not yet applied."""
        return session_id in self._pending

    def take(self) -> dict[str, ActivityStamp]:
        """Remove and return the pending stamps (empty when there are none)."""
        with self._lock:
            if not self._pending:
                return {}
            taken, self._pending = self._pending, {}
            return taken

    def restore(self, taken: dict[str, ActivityStamp]) -> None:
        """Requeue stamps from a transaction that rolled back; newest per session still wins."""
        if not taken:
            return
        with self._lock:
            for session_id, (when, description, provenance) in taken.items():
                current = self._pending.get(session_id)
                if current is None or when > current[0]:
                    self._pending[session_id] = (when, description, provenance)

    def drain_into(self, conn) -> dict[str, ActivityStamp]:
        """Apply every pending stamp on ``conn`` inside the caller's open transaction.

        Returns what was drained so the caller can :meth:`restore` it when the transaction does
        not commit. Never begins or commits a transaction of its own; a failed drain restores its
        stamps before the error propagates.
        """
        taken = self.take()
        try:
            for session_id, (when, description, provenance) in taken.items():
                conn.execute(_UPDATE_SQL, (when, description, provenance, session_id, when))
        except BaseException:
            self.restore(taken)
            raise
        return taken
