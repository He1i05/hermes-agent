"""Tests for the store holder's WAL checkpoint strategy (issue #45383, StoreContention 2026-12).

Verifies that ALL checkpoints on the shared state.db use PASSIVE mode:
periodic, close(), and pre-VACUUM. TRUNCATE fires a full WAL reset, and
transient per-cron-run connections closing many times an hour would race
the live gateway writer and corrupt B-tree pages (#45383).

Also pins the periodic checkpoint OFF the writer path: it runs on a dedicated
connection and never holds the writer mutex, so a slow checkpoint cannot make a
concurrent writer (the delegation-ledger sweep with its 10 s patience) time out.
"""

import logging
import sqlite3
import threading
import time
from unittest.mock import MagicMock

import pytest

from persistence.sqlite import _registry
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.admin import SQLiteStoreAdmin
from persistence.sqlite.admin._maintenance import _FtsStorageOptimizer


class TrackingConnection:
    """sqlite3.Connection proxy that records executed SQL strings."""

    def __init__(self, conn):
        self._conn = conn
        self.execute_calls = []

    def execute(self, sql, *args, **kwargs):
        self.execute_calls.append(sql)
        return self._conn.execute(sql, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._conn, name)


class BlockingCheckpointConnection(TrackingConnection):
    """Stands in for the dedicated checkpoint connection and parks inside the checkpoint."""

    def __init__(self, conn, entered, release):
        super().__init__(conn)
        self._entered = entered
        self._release = release

    def execute(self, sql, *args, **kwargs):
        if "wal_checkpoint" in sql.lower():
            self._entered.set()
            if not self._release.wait(20):
                raise AssertionError("checkpoint was never released")
        return super().execute(sql, *args, **kwargs)


class WriterConnProbe(TrackingConnection):
    """Writer-connection proxy: records checkpoints and signals when it is closed."""

    def __init__(self, conn, closed=None):
        super().__init__(conn)
        self._closed = closed

    def close(self):
        if self._closed is not None:
            self._closed.set()
        return self._conn.close()


@pytest.fixture()
def db(tmp_path):
    """Create a store holder with a temp database file."""
    db_path = tmp_path / "test_state.db"
    session_db = StoreHolder(db_path)
    yield session_db
    try:
        session_db.close()
    except Exception:
        pass


class TestTryWalCheckpointPassive:
    """_try_wal_checkpoint() should use PASSIVE mode on a dedicated connection."""

    def test_checkpoint_uses_passive_mode(self, db, monkeypatch):
        """PASSIVE checkpoint does not require exclusive lock: safe for large DBs."""
        writer = WriterConnProbe(db._conn)
        db._conn = writer
        checkpoint_conn = TrackingConnection(sqlite3.connect(db.db_path))
        monkeypatch.setattr(db, "_open_checkpoint_conn", lambda: checkpoint_conn)

        db._try_wal_checkpoint()

        passive_calls = [c for c in checkpoint_conn.execute_calls if "wal_checkpoint(PASSIVE)" in c]
        truncate_calls = [c for c in checkpoint_conn.execute_calls if "wal_checkpoint(TRUNCATE)" in c]
        assert len(passive_calls) == 1, (
            f"Expected 1 PASSIVE checkpoint call, got {len(passive_calls)}"
        )
        assert len(truncate_calls) == 0, (
            "Periodic checkpoint should NOT use TRUNCATE"
        )
        assert writer.execute_calls == [], (
            "the periodic checkpoint must not run on the writer connection"
        )

    def test_failed_checkpoint_never_raises_and_is_not_silent(self, db, caplog):
        """The periodic checkpoint runs from the write path: a failing PASSIVE
        checkpoint must not raise into the caller, and must leave a WARNING."""
        class FailingCheckpointConn:
            def execute(self, sql, *args, **kwargs):
                raise sqlite3.OperationalError("disk I/O error")

            def close(self):
                pass

        db._open_checkpoint_conn = FailingCheckpointConn
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            db._try_wal_checkpoint()
        assert any(r.levelno >= logging.WARNING for r in caplog.records)




class TestCloseUsesPassive:
    """close() must use PASSIVE. Transient per-cron-run store holder connections
    close many times an hour; a TRUNCATE reset there races the live gateway
    writer on the large WAL DB and corrupts B-tree pages (#45383)."""

    def test_close_uses_passive_mode(self, db):
        """close() checkpoints PASSIVE, never TRUNCATE."""
        real_conn = db._conn
        execute_calls = []

        def tracking_execute(sql, *args, **kwargs):
            execute_calls.append(sql)
            return real_conn.execute(sql, *args, **kwargs)

        mock_conn = MagicMock()
        mock_conn.execute.side_effect = tracking_execute
        db._conn = mock_conn

        db.close()

        truncate_calls = [c for c in execute_calls if "wal_checkpoint(TRUNCATE)" in c]
        passive_calls = [c for c in execute_calls if "wal_checkpoint(PASSIVE)" in c]
        assert len(truncate_calls) == 0, (
            "close() must NOT TRUNCATE (races the live gateway writer, #45383)"
        )
        assert len(passive_calls) == 1, (
            f"Expected 1 PASSIVE checkpoint at close, got {len(passive_calls)}"
        )

    def test_failed_checkpoint_at_close_still_releases_the_handle(self, db):
        """close() is best-effort about the checkpoint: a failing PASSIVE at
        close must neither raise nor leave the handle open."""
        real_conn = db._conn
        mock_conn = MagicMock()
        mock_conn.execute.side_effect = sqlite3.OperationalError("database is locked")
        db._conn = mock_conn
        try:
            db.close()
        finally:
            real_conn.close()

        assert db._conn is None
        mock_conn.close.assert_called()



class TestVacuumUsesPassive:
    """Manual vacuum paths must checkpoint PASSIVE, never TRUNCATE."""

    def test_vacuum_uses_passive_before_vacuum(self, tmp_path):
        """The admin's vacuum() checkpoints PASSIVE before VACUUM.

        A TRUNCATE checkpoint AFTER the VACUUM is expected: VACUUM rewrites
        every page through the WAL, so without it a 3 GB database leaves a
        3 GB state.db-wal behind and `sessions optimize` becomes a net disk
        LOSS. The #45383 tearing concern is about truncating while another
        writer is mid-transaction: the pre-VACUUM checkpoint stays PASSIVE
        for that reason; the post-VACUUM truncate runs under the same
        exclusive-lock window the VACUUM itself required.
        """
        db = _registry.acquire(tmp_path / "test_state.db")  # the admin vacuums on the registry's writer
        real_conn = db._conn
        tracking_conn = TrackingConnection(real_conn)
        db._conn = tracking_conn

        SQLiteStoreAdmin(db.db_path, read_only=False).vacuum()

        checkpoint_calls = [
            c for c in tracking_conn.execute_calls if "wal_checkpoint" in c.lower()
        ]
        truncate_calls = [c for c in checkpoint_calls if "TRUNCATE" in c]
        passive_calls = [c for c in checkpoint_calls if "PASSIVE" in c]
        vacuum_calls = [
            c for c in tracking_conn.execute_calls if c.strip().upper() == "VACUUM"
        ]
        assert passive_calls == ["PRAGMA wal_checkpoint(PASSIVE)"]
        assert vacuum_calls == ["VACUUM"]
        assert truncate_calls == ["PRAGMA wal_checkpoint(TRUNCATE)"]
        vacuum_index = tracking_conn.execute_calls.index(vacuum_calls[0])
        assert tracking_conn.execute_calls.index(passive_calls[0]) < vacuum_index
        # TRUNCATE must come only AFTER the VACUUM (never before it).
        assert tracking_conn.execute_calls.index(truncate_calls[0]) > vacuum_index

    def test_optimize_storage_uses_passive_after_vacuum(self, db):
        """optimize_fts_storage() checkpoints PASSIVE after its VACUUM."""
        real_conn = db._conn
        tracking_conn = TrackingConnection(real_conn)
        db._conn = tracking_conn

        result = _FtsStorageOptimizer(db).optimize_fts_storage(vacuum=True)

        checkpoint_calls = [
            c for c in tracking_conn.execute_calls if "wal_checkpoint" in c.lower()
        ]
        truncate_calls = [c for c in checkpoint_calls if "TRUNCATE" in c]
        passive_calls = [c for c in checkpoint_calls if "PASSIVE" in c]
        vacuum_calls = [
            c for c in tracking_conn.execute_calls if c.strip().upper() == "VACUUM"
        ]
        assert result["ok"] is True
        assert result["vacuumed"] is True
        assert truncate_calls == []
        assert passive_calls == ["PRAGMA wal_checkpoint(PASSIVE)"]
        assert vacuum_calls == ["VACUUM"]
        assert tracking_conn.execute_calls.index(
            vacuum_calls[0]
        ) < tracking_conn.execute_calls.index(passive_calls[0])


class TestCheckpointFrequency:
    """Checkpoint triggers every N writes."""

    def test_checkpoint_triggers_at_interval(self, db):
        """The periodic checkpoint hook is consulted every _CHECKPOINT_EVERY_N_WRITES writes."""
        call_count = [0]
        original = db._maybe_wal_checkpoint

        def counting_checkpoint():
            call_count[0] += 1
            original()

        db._maybe_wal_checkpoint = counting_checkpoint

        # Write exactly _CHECKPOINT_EVERY_N_WRITES sessions to trigger one checkpoint
        n = db._CHECKPOINT_EVERY_N_WRITES
        for i in range(n):
            db._execute_write(lambda conn, _i=i: conn.execute(
                "INSERT INTO sessions (id, source, started_at) VALUES (?, ?, ?)",
                (f"sess_{_i}", "test", time.time()),
            ))

        assert call_count[0] == 1, (
            f"Expected 1 checkpoint after {n} writes, got {call_count[0]}"
        )


class TestPeriodicCheckpointLeavesTheWriterPath:
    """The periodic checkpoint must never make a writer queue behind it.

    Regression for the 2026-12-01..04 StoreContention burst: the checkpoint ran
    on the writer connection under the writer mutex, so one long checkpoint made
    every queued writer (first of all the delegation-ledger sweep, patience 10 s)
    time out.
    """

    def test_slow_checkpoint_does_not_hold_the_writer_mutex(self, db, monkeypatch):
        entered, release = threading.Event(), threading.Event()
        # Both the writer connection and the dedicated checkpoint connection park inside the
        # checkpoint: on the pre-fix code the checkpoint runs on self._conn under self._lock
        # (so this test goes red there), on the fixed code it runs on _open_checkpoint_conn.
        writer = BlockingCheckpointConnection(db._conn, entered, release)
        db._conn = writer
        checkpoint_conn = sqlite3.connect(db.db_path, check_same_thread=False)
        checkpoint_wrapper = BlockingCheckpointConnection(checkpoint_conn, entered, release)
        monkeypatch.setattr(
            db, "_open_checkpoint_conn", lambda: checkpoint_wrapper, raising=False,
        )

        checkpoint = threading.Thread(target=db._try_wal_checkpoint, daemon=True)
        checkpoint.start()
        try:
            assert entered.wait(10), "the checkpoint never started"

            # While the checkpoint is parked, the writer mutex must be free.
            acquired = db._lock.acquire(timeout=2.0)
            try:
                assert acquired, "the periodic checkpoint held the writer mutex"
            finally:
                if acquired:
                    db._lock.release()

            # ...and a real write must land while the checkpoint is still running.
            errors, written = [], []

            def write_one():
                try:
                    written.append(db._execute_write(
                        lambda conn: conn.execute(
                            "INSERT INTO sessions (id, source, started_at) VALUES (?, ?, ?)",
                            ("during-checkpoint", "test", time.time()),
                        )
                    ))
                except BaseException as exc:  # surfaced by the assertion below
                    errors.append(exc)

            writer_thread = threading.Thread(target=write_one, daemon=True)
            writer_thread.start()
            writer_thread.join(10)
            assert not writer_thread.is_alive(), "a writer had to wait for the checkpoint"
            assert not errors, f"a writer failed while the checkpoint ran: {errors!r}"
            assert len(written) == 1
        finally:
            release.set()
            checkpoint.join(10)
            db._conn = writer._conn
            checkpoint_conn.close()

        assert not [c for c in writer.execute_calls if "wal_checkpoint" in c.lower()], (
            "the periodic checkpoint must not run on the writer connection"
        )

    def test_periodic_checkpoint_gate_never_takes_the_writer_mutex(self, db, monkeypatch):
        """The periodic gate must not acquire ``_lock`` at all — not even paired.

        Regression for the #37 hand-merge: the gate acquired the writer mutex and returned
        on three paths (missing WAL sidecar, below the size floor, after the checkpoint)
        without releasing it, so the 50th write left the mutex held and deadlocked the next
        writer and ``close()``. A plain try/finally is not the fix either: it would hold the
        writer mutex for the whole checkpoint — the StoreContention (2026-12-01..04) this
        dedicated connection exists to remove.
        """
        db._execute_write(lambda conn: conn.execute(
            "INSERT INTO sessions (id, source, started_at) VALUES (?, ?, ?)",
            ("gate-probe", "test", time.time()),
        ))
        monkeypatch.setattr(type(db), "_CHECKPOINT_MIN_WAL_BYTES", 1)
        db._last_checkpoint_at = 0.0
        entered, release = threading.Event(), threading.Event()
        checkpoint_conn = sqlite3.connect(db.db_path, check_same_thread=False)
        monkeypatch.setattr(
            db, "_open_checkpoint_conn",
            lambda: BlockingCheckpointConnection(checkpoint_conn, entered, release),
            raising=False,
        )

        gate = threading.Thread(target=db._maybe_wal_checkpoint, daemon=True)
        gate.start()
        try:
            assert entered.wait(10), "the periodic checkpoint never started"
            acquired = db._lock.acquire(timeout=2.0)
            try:
                assert acquired, "the periodic checkpoint gate held the writer mutex"
            finally:
                if acquired:
                    db._lock.release()
        finally:
            release.set()
            gate.join(10)
            checkpoint_conn.close()
        assert not gate.is_alive()
        assert not db._lock.locked(), "the periodic checkpoint gate leaked the writer mutex"

    def test_close_waits_for_an_in_flight_checkpoint(self, db, monkeypatch):
        """close() must not unlink the WAL under a checkpoint (#102827)."""
        entered, release = threading.Event(), threading.Event()
        writer_closed = threading.Event()
        db._conn = WriterConnProbe(db._conn, closed=writer_closed)
        checkpoint_conn = sqlite3.connect(db.db_path, check_same_thread=False)
        monkeypatch.setattr(
            db, "_open_checkpoint_conn",
            lambda: BlockingCheckpointConnection(checkpoint_conn, entered, release),
            raising=False,
        )

        checkpoint = threading.Thread(target=db._try_wal_checkpoint, daemon=True)
        checkpoint.start()
        try:
            assert entered.wait(10), "the checkpoint never started"
            closer = threading.Thread(target=db.close, daemon=True)
            closer.start()
            try:
                assert not writer_closed.wait(2.0), (
                    "close() closed the writer connection under an in-flight checkpoint"
                )
            finally:
                release.set()
            closer.join(20)
            assert not closer.is_alive(), "close() never finished after the checkpoint"
            assert writer_closed.is_set()
        finally:
            release.set()
            checkpoint.join(20)
