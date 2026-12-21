"""A session-activity heartbeat never waits out a busy writer: it defers and lands with the next write.

``touch_session_activity`` is an observation-only 60 s heartbeat on the response path with a
sub-second writer-mutex budget. A holder busy behind a long write callback (transcript append,
model-config patch, a WAL checkpoint fsync) used to refuse the stamp with ``WriterMutexTimeout`` and
log an in-process ``writer mutex unavailable`` WARNING — 20 of 23 such warnings on 2026-12-21.
These cases pin the replacement contract end to end:

* the refused stamp returns at once without raising or warning, and the next write transaction
  applies it (before that transaction's own callback, so a clear drains it and then clears);
* deferred stamps coalesce to the newest ``when`` per session, newest-wins regardless of arrival;
* a rolled-back write hands its drained stamps back, and ``close()`` applies what is still pending.
"""

import logging
import sqlite3
import threading
import time
from contextlib import closing

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.write import WriterMutexTimeout
from persistence.sqlite.conversation._store.activity import clear_session_activity_labels, touch_session_activity
from persistence.sqlite.conversation._store.sessions import create_session, get_session
from session_rules.activity import ActivityProvenance
from tests.waiting import wait_until

OWNED = "owned"
OTHER = "other"


@pytest.fixture()
def db(tmp_path, monkeypatch):
    handle = StoreHolder(tmp_path / "state.db")
    create_session(handle, OWNED, "test")
    create_session(handle, OTHER, "test")
    # The heartbeat budget: a test holds the mutex for a fraction of a second instead of the real 0.5 s.
    monkeypatch.setattr(StoreHolder, "_ACTIVITY_WRITE_PATIENCE_S", 0.05)
    yield handle
    handle.close()


def _hold_writer_mutex(db, hold_s=10.0):
    """Hold the writer mutex through the real write path (a slow callback); returns ``(thread, release)``."""
    held, release = threading.Event(), threading.Event()

    def slow_write(conn):
        held.set()
        if not release.wait(hold_s):
            raise AssertionError("slow writer was never released")

    holder = threading.Thread(target=lambda: db._execute_write(slow_write), name="slow-transcript-writer", daemon=True)
    holder.start()
    assert held.wait(5), "holder never took the writer mutex"
    return holder, release


def _activity(db, session_id):
    row = get_session(db, session_id)
    return row["last_activity_at"], row["last_activity_description"], row["last_activity_provenance"]


def test_activity_stamp_defers_when_the_writer_mutex_is_held(db, caplog):
    """While a long writer holds the mutex, the heartbeat returns without raising or warning; the
    next write transaction lands its stamp."""
    holder, release = _hold_writer_mutex(db)
    try:
        started = time.monotonic()
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            touch_session_activity(db, OWNED, 123.0, description="receiving stream response")
        elapsed = time.monotonic() - started
        warnings = [r.getMessage() for r in caplog.records if "writer mutex unavailable" in r.getMessage()]
    finally:
        release.set()
        holder.join(5)
    assert elapsed < 2.0, f"the activity heartbeat waited {elapsed:.2f}s on a held writer mutex"
    assert warnings == [], warnings
    assert _activity(db, OWNED) == (None, None, None), "the stamp landed before the mutex was free"
    # Any later write transaction drains the deferred stamp (here: a plain no-op transaction).
    db._execute_write(lambda conn: None)
    assert _activity(db, OWNED) == (123.0, "receiving stream response", ActivityProvenance.UNKNOWN.value)


def test_deferred_stamps_coalesce_to_the_newest_per_session(db):
    """Deferred stamps keep the newest ``when`` per session (the SQL ``last_activity_at < when``
    guard), older ones are no-ops, and one session's stamps never affect another's."""
    holder, release = _hold_writer_mutex(db)
    try:
        touch_session_activity(db, OWNED, 200.0, description="second")
        touch_session_activity(db, OWNED, 100.0, description="older")
        touch_session_activity(db, OWNED, 150.0, description="between")
        touch_session_activity(db, OTHER, 120.0, description="other")
    finally:
        release.set()
        holder.join(5)
    db._execute_write(lambda conn: None)
    assert _activity(db, OWNED) == (200.0, "second", ActivityProvenance.UNKNOWN.value)
    assert _activity(db, OTHER) == (120.0, "other", ActivityProvenance.UNKNOWN.value)
    # An already-newer stored stamp still wins over a deferred older one.
    touch_session_activity(db, OWNED, 50.0, description="stale")  # the mutex is free: a plain no-op write
    assert _activity(db, OWNED) == (200.0, "second", ActivityProvenance.UNKNOWN.value)


def test_clear_labels_drains_a_deferred_label_then_clears_it(db):
    """A deferred "compressing" label may not resurface after the turn ends: the clear's own write
    transaction applies the pending stamp first (its timestamp still lands) and then empties labels."""
    holder, release = _hold_writer_mutex(db)
    try:
        touch_session_activity(db, OWNED, 123.0, description="compressing", provenance="agent.compression")
    finally:
        release.set()
        holder.join(5)
    clear_session_activity_labels(db, OWNED)
    assert _activity(db, OWNED) == (123.0, "", ActivityProvenance.UNKNOWN.value)


def test_a_rolled_back_write_hands_drained_stamps_back(db):
    """A stamp drained into a transaction that rolls back is requeued and lands on the next commit."""
    holder, release = _hold_writer_mutex(db)
    try:
        touch_session_activity(db, OWNED, 321.0, description="during outage")
    finally:
        release.set()
        holder.join(5)

    def fail(conn):
        raise RuntimeError("fixture: callback failed after the drain")

    with pytest.raises(RuntimeError, match="callback failed"):
        db._execute_write(fail)
    assert _activity(db, OWNED) == (None, None, None), "a rolled-back drain must not commit the stamp"
    db._execute_write(lambda conn: None)
    assert _activity(db, OWNED) == (321.0, "during outage", ActivityProvenance.UNKNOWN.value)


def test_close_applies_a_still_pending_stamp(tmp_path, monkeypatch):
    """A deferred stamp is not lost at teardown: ``close()`` commits what is still pending."""
    monkeypatch.setattr(StoreHolder, "_ACTIVITY_WRITE_PATIENCE_S", 0.05)
    path = tmp_path / "close.db"
    handle = StoreHolder(path)
    try:
        create_session(handle, OWNED, "test")
        holder, release = _hold_writer_mutex(handle)
        try:
            touch_session_activity(handle, OWNED, 456.0, description="at teardown")
        finally:
            release.set()
            holder.join(5)
        assert _activity(handle, OWNED) == (None, None, None)
    finally:
        handle.close()
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
        row = conn.execute(
            "SELECT last_activity_at, last_activity_description FROM sessions WHERE id = ?", (OWNED,)
        ).fetchone()
    assert row == (456.0, "at teardown")
