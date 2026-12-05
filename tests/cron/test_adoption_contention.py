"""Regression for the adoption race: 2026-12-01 (kanban t_ebe7a430) and 2026-12-05 (t_3cf8072c).

2026-12-01: two restart-safe cron workers were adopted within one second of each other. The winner
held the executions ledger; the loser's handoff UPDATE raised ``database is locked``, so one
attempt was never adopted and neither worker acknowledged inside the ack ceiling. The handoff
write became a ``BEGIN IMMEDIATE`` compare-and-set with a bounded lock retry, and the ack ceiling
derived from the measured cold-boot p100 plus that retry budget.

2026-12-05: the retry could not fire. Each attempt opened its connection with the ledger's 30 s
``busy_timeout`` while the retry deadline was 15 s, so a busy-handler-absorbed storm expired the
budget before the first raise was inspected (``attempts=1, elapsed=30.36 s``), and the failure
lane then wrote ``retry_pending=0`` — the occurrence was unretryable and the slot was lost. A
contended attempt now waits ``ADOPTION_ATTEMPT_BUSY_TIMEOUT_MS``, and a claim its restart-safe
worker never adopted is booked with a retry intent instead of dying silently.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# Prints READY before it touches the ledger, so the parent knows both workers are about to write
# while it still holds the write lock.
_WORKER = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "import cron.executions as executions\n"
    "executions.EXECUTIONS_FILE = Path(sys.argv[2])\n"
    "sys.stdout.write('READY\\n')\n"
    "sys.stdout.flush()\n"
    "row = executions.adopt_claimed_execution(sys.argv[1])\n"
    "sys.stdout.write(json.dumps({'adopted': bool(row), 'status': (row or {}).get('status')}) + '\\n')\n"
    "sys.stdout.flush()\n"
)


def _ledger(tmp_path, monkeypatch):
    from cron import executions

    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "executions.db")
    return executions


def test_ack_ceiling_covers_a_healthy_boot_plus_the_lock_retry_budget():
    """The ceiling is the measured cold-boot p100 plus the retry budget, not an unrelated number:
    a ceiling shorter than that sum would expire the dead-owner recovery window while a healthy
    worker was still retrying a contended ledger."""
    from cron import executions

    assert executions._MEASURED_ADOPTION_P100_SECONDS >= 12.0
    assert executions.ADOPTION_LOCK_RETRY_BUDGET_SECONDS > 0
    assert executions.HANDOFF_ADOPTION_GRACE_SECONDS == pytest.approx(
        executions._MEASURED_ADOPTION_P100_SECONDS
        + executions.ADOPTION_LOCK_RETRY_BUDGET_SECONDS
    )


def test_adoption_write_retries_a_transient_locked_ledger(tmp_path, monkeypatch):
    executions = _ledger(tmp_path, monkeypatch)
    record = executions.create_execution("job-retry", source="builtin")
    assert executions.mark_execution_handoff_pending(record["id"]) is not None

    real_transaction = executions._transaction
    attempts = {"n": 0, "busy": []}

    def flaky(*, immediate: bool = False, busy_timeout_ms=None):
        attempts["n"] += 1
        attempts["busy"].append(busy_timeout_ms)
        if attempts["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_transaction(immediate=immediate, busy_timeout_ms=busy_timeout_ms)

    monkeypatch.setattr(executions, "_transaction", flaky)
    monkeypatch.setattr(executions, "_ADOPTION_LOCK_RETRY_BASE_SECONDS", 0.0)

    adopted = executions.adopt_claimed_execution(record["id"])

    assert adopted is not None
    assert adopted["status"] == "running"
    assert attempts["n"] == 2
    # One attempt may not consume the whole retry budget: the ledger's 30 s wait is 2x the 15 s
    # deadline, so every attempt after the first raise was already out of time (2026-12-05).
    assert attempts["busy"] == [executions.ADOPTION_ATTEMPT_BUSY_TIMEOUT_MS] * 2
    assert executions.ADOPTION_ATTEMPT_BUSY_TIMEOUT_MS >= 5_000
    assert 2 * executions.ADOPTION_ATTEMPT_BUSY_TIMEOUT_MS <= int(
        executions.ADOPTION_LOCK_RETRY_BUDGET_SECONDS * 1000)


def test_adoption_of_a_row_already_taken_is_refused_not_retried(tmp_path, monkeypatch):
    """A lost compare-and-set is a verdict, never a lock retry: only the winner runs side effects."""
    executions = _ledger(tmp_path, monkeypatch)
    record = executions.create_execution("job-cas", source="builtin")
    assert executions.mark_execution_handoff_pending(record["id"]) is not None
    assert executions.adopt_claimed_execution(record["id"]) is not None

    real_transaction = executions._transaction
    attempts = {"n": 0}

    def counting(*, immediate: bool = False, busy_timeout_ms=None):
        attempts["n"] += 1
        return real_transaction(immediate=immediate, busy_timeout_ms=busy_timeout_ms)

    monkeypatch.setattr(executions, "_transaction", counting)

    assert executions.adopt_claimed_execution(record["id"]) is None
    assert attempts["n"] <= 1


def test_two_adoptions_under_a_second_apart_survive_a_contended_ledger(tmp_path, monkeypatch):
    executions = _ledger(tmp_path, monkeypatch)
    first = executions.create_execution("job-a", source="builtin")
    second = executions.create_execution("job-b", source="builtin")
    assert executions.mark_execution_handoff_pending(first["id"]) is not None
    assert executions.mark_execution_handoff_pending(second["id"]) is not None

    # The dispatching gateway (or a sibling worker) holds the write lock while both workers boot,
    # exactly the shape of the incident: two handoffs in the same second.
    holder = sqlite3.connect(tmp_path / "executions.db", timeout=0.1, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("UPDATE executions SET claimed_at=claimed_at")
    workers: list[subprocess.Popen] = []
    try:
        workers.append(_spawn_worker(first["id"], tmp_path))
        assert _read_ready(workers[0]) is not None
        workers.append(_spawn_worker(second["id"], tmp_path))
        assert _read_ready(workers[1]) is not None
        # The first worker has been writing against a held lock since before the second booted;
        # a lost adoption would already have exited non-zero here.
        assert workers[0].poll() is None
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    results = [_finish(worker) for worker in workers]
    assert [r["adopted"] for r in results] == [True, True], results
    assert [r["status"] for r in results] == ["running", "running"], results

    adopted_pids = {executions.get_execution(first["id"])["pid"],
                    executions.get_execution(second["id"])["pid"]}
    assert len(adopted_pids) == 2


def test_adoption_write_retries_a_real_held_write_lock_until_released(tmp_path, monkeypatch):
    """A second connection holding ``BEGIN IMMEDIATE`` must cost an ATTEMPT, not the budget: the
    write retries the whole compare-and-set and lands as soon as the lock is released."""
    executions = _ledger(tmp_path, monkeypatch)
    record = executions.create_execution("job-held-lock", source="builtin")
    assert executions.mark_execution_handoff_pending(record["id"]) is not None

    # One attempt's busy wait is production-sized (5 s). Shrink it so the release below lands
    # after the first attempt and inside the budget, exercising a real retry.
    monkeypatch.setattr(executions, "ADOPTION_ATTEMPT_BUSY_TIMEOUT_MS", 200)
    holder = sqlite3.connect(tmp_path / "executions.db", timeout=0.1, isolation_level=None,
                             check_same_thread=False)
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("UPDATE executions SET claimed_at=claimed_at")
    release = threading.Timer(1.0, holder.rollback)
    release.start()

    busy_timeouts = []
    real_transaction = executions._transaction

    def counting(*, immediate=False, busy_timeout_ms=None):
        busy_timeouts.append(busy_timeout_ms)
        return real_transaction(immediate=immediate, busy_timeout_ms=busy_timeout_ms)

    monkeypatch.setattr(executions, "_transaction", counting)
    try:
        adopted = executions.adopt_claimed_execution(record["id"])
    finally:
        release.join()
        holder.close()

    assert adopted is not None, "a held lock released inside the budget still lost the slot"
    assert adopted["status"] == "running"
    assert len(busy_timeouts) >= 2, busy_timeouts
    assert set(busy_timeouts) == {executions.ADOPTION_ATTEMPT_BUSY_TIMEOUT_MS}
    assert adopted["retry_pending"] == 0


def test_exhausted_adoption_books_a_retry_intent_instead_of_losing_the_slot(tmp_path, monkeypatch):
    """A lock outlasting the whole budget leaves the claim unadopted — and the failure lane's
    terminal write must book a retry intent, not ``retry_pending=0`` (2026-12-05 10:45Z)."""
    executions = _ledger(tmp_path, monkeypatch)
    record = executions.create_execution("job-slot-loss", source="builtin")
    assert executions.mark_execution_handoff_pending(record["id"]) is not None

    monkeypatch.setattr(executions, "ADOPTION_LOCK_RETRY_BUDGET_SECONDS", 1.0)
    monkeypatch.setattr(executions, "ADOPTION_ATTEMPT_BUSY_TIMEOUT_MS", 100)
    monkeypatch.setattr(executions, "_ADOPTION_LOCK_RETRY_BASE_SECONDS", 0.0)
    holder = sqlite3.connect(tmp_path / "executions.db", timeout=0.1, isolation_level=None,
                             check_same_thread=False)
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("UPDATE executions SET claimed_at=claimed_at")
    try:
        with pytest.raises(sqlite3.OperationalError) as caught:
            executions.adopt_claimed_execution(record["id"])
        assert "locked" in str(caught.value).lower()
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    row = executions.get_execution(record["id"])
    assert row["status"] == "claimed", "the adoption CAS must not have landed"
    assert row["handoff_pending"] == 1, "nothing ran, so the handoff is still the gateway's"

    finished = executions.finish_execution(
        record["id"], success=False, error="sqlite3.OperationalError: database is locked")
    assert finished is not None
    assert finished["status"] == "failed"
    assert finished["retry_pending"] == 1, "the occurrence was silently dropped"
    assert finished["retry_at"]
    assert [r["id"] for r in executions.pending_retry_intents()] == [record["id"]]


def test_a_failed_run_that_did_adopt_books_no_retry_intent(tmp_path, monkeypatch):
    """Only a claim nothing ran is re-picked: a run that adopted and then failed is a job-caused
    failure and keeps the ledger's ``retry_pending=0``."""
    executions = _ledger(tmp_path, monkeypatch)
    record = executions.create_execution("job-failed-body", source="builtin")
    assert executions.mark_execution_handoff_pending(record["id"]) is not None
    assert executions.adopt_claimed_execution(record["id"]) is not None

    finished = executions.finish_execution(record["id"], success=False, error="model exploded")
    assert finished is not None
    assert finished["status"] == "failed"
    assert finished["retry_pending"] == 0
    assert finished["retry_at"] is None


def test_adoption_write_retries_sqlite_locked_as_well_as_busy(tmp_path, monkeypatch):
    """``SQLITE_LOCKED`` renders as "database table is locked" — the old substring test re-raised
    it immediately, while the outer adoption loop counted it as contention."""
    executions = _ledger(tmp_path, monkeypatch)
    record = executions.create_execution("job-table-locked", source="builtin")
    assert executions.mark_execution_handoff_pending(record["id"]) is not None

    real_transaction = executions._transaction
    attempts = {"n": 0}

    def locked_once(*, immediate=False, busy_timeout_ms=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            error = sqlite3.OperationalError("database table is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_LOCKED
            raise error
        return real_transaction(immediate=immediate, busy_timeout_ms=busy_timeout_ms)

    monkeypatch.setattr(executions, "_transaction", locked_once)
    monkeypatch.setattr(executions, "_ADOPTION_LOCK_RETRY_BASE_SECONDS", 0.0)

    adopted = executions.adopt_claimed_execution(record["id"])
    assert adopted is not None and adopted["status"] == "running"
    assert attempts["n"] == 2


def test_adoption_write_surfaces_a_non_contention_error_immediately(tmp_path, monkeypatch):
    executions = _ledger(tmp_path, monkeypatch)
    record = executions.create_execution("job-broken", source="builtin")
    assert executions.mark_execution_handoff_pending(record["id"]) is not None

    attempts = {"n": 0}

    def broken(*, immediate=False, busy_timeout_ms=None):
        attempts["n"] += 1
        error = sqlite3.OperationalError("no such table: executions_gone")
        error.sqlite_errorcode = sqlite3.SQLITE_ERROR
        raise error

    monkeypatch.setattr(executions, "_transaction", broken)

    with pytest.raises(sqlite3.OperationalError) as caught:
        executions.adopt_claimed_execution(record["id"])
    assert "no such table" in str(caught.value)
    assert attempts["n"] == 1


def test_three_concurrent_adopters_lose_no_slot(tmp_path, monkeypatch):
    """The 3-worker burst shape: three restarted workers adopt three claims in the same tick while
    a writer holds the ledger lock. Every claim must end ``running``."""
    executions = _ledger(tmp_path, monkeypatch)
    rows = [executions.create_execution(f"job-burst-{index}", source="builtin")
            for index in range(3)]
    for row in rows:
        assert executions.mark_execution_handoff_pending(row["id"]) is not None

    holder = sqlite3.connect(tmp_path / "executions.db", timeout=0.1, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("UPDATE executions SET claimed_at=claimed_at")
    workers: list[subprocess.Popen] = []
    try:
        for row in rows:
            workers.append(_spawn_worker(row["id"], tmp_path))
            assert _read_ready(workers[-1]) is not None
        assert all(worker.poll() is None for worker in workers)
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    results = [_finish(worker) for worker in workers]
    assert [r["adopted"] for r in results] == [True, True, True], results
    assert [r["status"] for r in results] == ["running", "running", "running"], results
    adopted_pids = {executions.get_execution(row["id"])["pid"] for row in rows}
    assert len(adopted_pids) == 3


def _spawn_worker(execution_id: str, tmp_path: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", _WORKER, execution_id,
         str(tmp_path / "executions.db")],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO_ROOT,
    )


def _read_ready(worker: subprocess.Popen) -> str | None:
    line = worker.stdout.readline()
    return line if line.strip() == "READY" else None


def _finish(worker: subprocess.Popen) -> dict:
    stdout, stderr = worker.communicate(timeout=60)
    assert worker.returncode == 0, stderr
    lines = [line for line in stdout.splitlines() if line.strip()]
    assert lines and lines[-1].startswith("{"), (stdout, stderr)
    return json.loads(lines[-1])
