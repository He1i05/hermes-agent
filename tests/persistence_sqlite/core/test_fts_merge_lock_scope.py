"""The incremental FTS merge pass is a short, accountable writer, not a minutes-long lock holder.

A pass used to take ``holder._lock`` directly for every table and command, so a large index kept
the writer mutex busy untracked (``_writer_owner`` stayed ``None``) and every queued writer was
refused. Each command now takes the mutex through ``writer_mutex_until`` for itself, the pass
stops at its wall-clock budget or when another writer holds the mutex, and a refused command never
fails maintenance.
"""

from __future__ import annotations

import threading
import time

import pytest

from persistence.sqlite._schema import _merge_fts_incrementally, _try_incremental_merge_fts
from persistence.sqlite._state import write as write_module
from persistence.sqlite._state.write import describe_site


class _DummyCursor:
    def fetchone(self):
        return None


class FakeConnection:
    """Records every statement; a ``'merge'`` command advances ``total_changes`` so the pass makes progress."""

    def __init__(self, *, on_execute=None):
        self.total_changes = 0
        self.calls = []
        self._on_execute = on_execute

    def execute(self, sql, params=()):
        self.calls.append((sql, params))
        if self._on_execute is not None:
            self._on_execute(sql, params)
        if "VALUES('merge'" in sql:
            self.total_changes += 2
        return _DummyCursor()


class FakeHolder:
    """The attributes the merge pass touches; a real ``threading.Lock`` records grants."""

    def __init__(self, conn, *, lock=None):
        self._lock = lock if lock is not None else threading.Lock()
        self._conn = conn
        self._fts_enabled = True
        self._fts_usermerge_floor_applied = False
        self._FTS_MERGE_COMMANDS_PER_PASS = 2
        self._FTS_MERGE_MAX_PAGES_PER_INDEX = 500
        self._writer_owner = None
        self.db_path = "fake-state.db"


def test_every_merge_command_runs_under_a_tracked_writer_mutex_grant():
    holder = FakeHolder(None)
    seen = []

    def on_execute(sql, _params):
        if "VALUES('merge'" in sql:
            seen.append((holder._writer_owner, holder._lock.locked()))

    holder._conn = FakeConnection(on_execute=on_execute)
    executed = _merge_fts_incrementally(holder, max_pages=10, max_commands=2, pass_budget_s=5.0)

    assert executed == 4  # 2 tables x 2 commands
    assert len(seen) == 4
    for owner, locked in seen:
        assert locked is True, "a merge command ran outside its writer-mutex grant"
        assert owner is not None, "the merge command held the mutex untracked"
        name, site, _since = owner
        assert name == threading.current_thread().name
        assert "merge_fts_incrementally" in describe_site(site)
    assert holder._writer_owner is None
    assert not holder._lock.locked()


class _HandoffLock:
    """Real mutex that runs a one-shot hook in the gap after the next release."""

    def __init__(self, hook):
        self._lock = threading.Lock()
        self._hook = hook

    def acquire(self, timeout=-1):
        if timeout is None or timeout < 0:
            return self._lock.acquire()
        return self._lock.acquire(timeout=timeout)

    def release(self):
        self._lock.release()
        hook, self._hook = self._hook, None
        if hook is not None:
            hook()

    def locked(self):
        return self._lock.locked()


def test_the_writer_mutex_is_released_between_commands():
    """A competing thread takes the mutex between two commands, and the pass then continues."""
    competitor_done = threading.Event()
    competitor_seen = []
    holder = None
    lock = None

    def hand_off():
        def competitor():
            acquired = lock.acquire(timeout=2.0)
            try:
                competitor_seen.append((holder._writer_owner, len(holder._conn.calls)))
            finally:
                if acquired:
                    lock.release()
                competitor_done.set()
        thread = threading.Thread(target=competitor, name="competing-writer", daemon=True)
        thread.start()
        assert competitor_done.wait(5), "the competing writer never ran between commands"
        thread.join(5)

    lock = _HandoffLock(hand_off)
    holder = FakeHolder(None, lock=lock)
    holder._conn = FakeConnection()

    executed = _merge_fts_incrementally(holder, max_pages=10, max_commands=2, pass_budget_s=5.0)

    assert competitor_done.is_set()
    assert executed == 4, "the pass did not continue after the competing writer released the mutex"
    owner, calls_at_handoff = competitor_seen[0]
    assert owner is None, "the competing writer saw a tracked owner that should have been cleared"
    before = [sql for sql, _ in holder._conn.calls[:calls_at_handoff]]
    after = [sql for sql, _ in holder._conn.calls[calls_at_handoff:]]
    assert not any("VALUES('merge'" in sql for sql in before), "a merge command ran before the handoff gap"
    assert any("VALUES('merge'" in sql for sql in after), "the pass did not resume after the competing writer"
    assert holder._writer_owner is None
    assert not lock.locked()


def test_budget_stops_the_pass_early_and_the_next_pass_resumes(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    def advance(_sql, _params):
        now[0] += 0.05

    holder = FakeHolder(FakeConnection(on_execute=advance))

    # deadline 100.18: the two table probes (->100.10), usermerge (->100.15), one merge (->100.20), then stop.
    executed = _merge_fts_incrementally(holder, max_pages=10, max_commands=2, pass_budget_s=0.18)

    assert executed == 1
    assert holder._fts_usermerge_floor_applied is False, "an early-stopped pass must not mark the floor applied"
    assert holder._writer_owner is None
    assert not holder._lock.locked(), "an early-stopped pass leaked the writer mutex"

    # Next cadence resumes from the stored index state and completes the pass.
    now[0] = 100.0
    resumed = _merge_fts_incrementally(holder, max_pages=10, max_commands=2, pass_budget_s=5.0)
    assert resumed == 4
    assert holder._fts_usermerge_floor_applied is True
    assert not holder._lock.locked()


def test_busy_writer_timeout_is_a_skipped_pass_not_an_error(monkeypatch):
    monkeypatch.setattr(write_module, "_FTS_MERGE_PASS_BUDGET_S", 0.05)
    holder = FakeHolder(FakeConnection())
    holder._lock.acquire()
    try:
        assert _try_incremental_merge_fts(holder) is None
    finally:
        holder._lock.release()

    assert holder._conn.calls == [], "no merge command may run while another writer holds the mutex"
    assert holder._writer_owner is None
    assert not holder._lock.locked(), "the skipped pass must not leave the writer mutex held"
