"""``write_health_reason`` stays inside one deadline when a held store forces it to probe a copy.

Regression: the probe copied the whole store into TMPDIR with no deadline, so ``hermes doctor`` never returned on a
~1 GB store, and every killed run left a full ``state.db`` copy (with -wal/-shm siblings) under ``cache/scratch``.
The guards below fail on that code: it has no budget constant, no ``deadline_at`` scan parameter, and no
leftover-snapshot check.
"""

from __future__ import annotations

import tempfile
import time

from persistence.core.admin import WRITE_PROBE_SKIPPED, HealthCheckUnavailable
from persistence.sqlite._state import repair
from persistence.sqlite.admin import SQLiteStoreAdmin, _doctor
from tests.persistence_sqlite.admin.test_doctor_parity import _held, _seed


def _scratch(tmp_path, monkeypatch):
    """A private TMPDIR, so a probe copy can only be seen here (tempfile caches its dir; set it directly)."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch


def test_a_held_store_over_the_cap_is_skipped_without_copying(tmp_path, monkeypatch):
    store = _seed(tmp_path / "state.db")
    scratch = _scratch(tmp_path, monkeypatch)
    monkeypatch.setattr(_doctor, "_WRITE_PROBE_SNAPSHOT_MAX_BYTES", 0, raising=False)

    with _held(store):
        reason = SQLiteStoreAdmin(store).write_health_reason(should_fix=False)

    assert reason == WRITE_PROBE_SKIPPED
    assert not list(scratch.iterdir()), "the skip must not touch the disk at all"


def test_the_copy_deadline_answers_could_not_run_instead_of_a_verdict(tmp_path, monkeypatch):
    store = _seed(tmp_path / "state.db")
    scratch = _scratch(tmp_path, monkeypatch)
    # The budget is the guard: on code without it the copy runs to completion and the probe answers "healthy".
    monkeypatch.setattr(_doctor, "_WRITE_PROBE_SNAPSHOT_BUDGET_S", 0.0, raising=False)
    monkeypatch.setattr(_doctor, "_WRITE_PROBE_SNAPSHOT_MAX_BYTES", 1 << 62, raising=False)

    started = time.monotonic()
    with _held(store):
        reason = SQLiteStoreAdmin(store).write_health_reason(should_fix=False)
    elapsed = time.monotonic() - started

    assert isinstance(reason, HealthCheckUnavailable), "an unfinished copy proves nothing about the store"
    assert "budget" in str(reason).lower()
    assert elapsed < 30, f"the deadline did not bound the copy ({elapsed:.1f}s)"
    assert not list(scratch.iterdir()), "the copy must not outlive the call"


def test_the_scan_deadline_answers_could_not_run_instead_of_damage(tmp_path):
    store = _seed(tmp_path / "state.db")

    exhausted = repair._db_opens_cleanly(store, deadline_at=time.monotonic() - 1.0)
    assert isinstance(exhausted, HealthCheckUnavailable) and "budget" in str(exhausted).lower()
    assert repair._db_opens_cleanly(store) is None  # unbounded (the default) still judges the store


def test_doctor_names_a_snapshot_a_killed_probe_left_behind(tmp_path):
    from hermes_cli.doctor_state import _ORPHANED_PROBE_SNAPSHOT_BYTES, orphaned_probe_snapshots

    scratch = tmp_path / "scratch"
    orphan = scratch / "tmpdeadbeef"
    orphan.mkdir(parents=True)
    with open(orphan / "state.db", "wb") as fh:  # sparse: the size without the disk cost
        fh.seek(_ORPHANED_PROBE_SNAPSHOT_BYTES + 1)
        fh.write(b"\0")
    small = scratch / "tmpother"
    small.mkdir()
    (small / "state.db").write_bytes(b"not a store copy")

    assert orphaned_probe_snapshots(scratch) == [orphan / "state.db"]
