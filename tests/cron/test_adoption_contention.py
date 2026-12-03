"""Regression for the 2026-12-01 adoption race (kanban t_ebe7a430).

Two restart-safe cron workers were adopted within one second of each other. The winner held the
executions ledger; the loser's handoff UPDATE raised ``database is locked``, so one attempt was
never adopted and neither worker acknowledged inside the ack ceiling. The handoff write now runs
as a ``BEGIN IMMEDIATE`` compare-and-set with a bounded lock retry, and the ack ceiling is derived
from the measured cold-boot p100 plus that retry budget instead of a round number.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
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
    # The connection opens with the LEDGER budget (>= the retry budget) as its busy timeout, so one
    # attempt can ride out an fsync storm instead of failing at open_db's 5 s default — and the
    # handoff path never gets a shorter timeout than e60de0709f gave every ledger connection.
    assert attempts["busy"] == [executions._ADOPTION_BUSY_TIMEOUT_MS] * 2
    assert executions._ADOPTION_BUSY_TIMEOUT_MS >= executions.LEDGER_BUSY_TIMEOUT_MS >= 30_000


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
