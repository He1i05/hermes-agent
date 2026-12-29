"""``apply_worker_receipt`` retries transient writer contention with bounded backoff.

A long maintenance pass (chunked session prune) can hold the in-process writer mutex past the
receipt's per-attempt patience; the retry must recover the exact receipt once the mutex frees,
keep the receipt idempotent under replay, still raise once the retry budget is spent, and never
retry a non-transient failure (refusal, disk error, handler bug).
"""

from __future__ import annotations

import sqlite3

import pytest

from persistence.core.errors import AuthorityRefusal, DiskFull, StoreContention
from persistence.sqlite._state.write import WriterMutexTimeout
from persistence.sqlite.workers import _receipt
from persistence.sqlite.workers._receipt import mutate_worker_execution
from tests.persistence_sqlite.workers._support import EXECUTION, SESSION, ident, seed_store


@pytest.fixture
def seeded(backend, scope_a):
    store = backend.open(scope_a)
    holder = store.holder()
    epoch = seed_store(store)
    return store, holder, epoch


def _fast_backoff(monkeypatch):
    monkeypatch.setattr(_receipt, "_RECEIPT_CONTENTION_BACKOFF_S", 0.001)
    monkeypatch.setattr(_receipt, "_RECEIPT_CONTENTION_BACKOFF_MAX_S", 0.002)


def _inject_write_errors(holder, monkeypatch, errors):
    """Wrap ``holder._execute_write`` to raise each of *errors* once, then run the real write."""
    real = holder._execute_write
    attempts = []

    def wrapped(fn, *args, **kwargs):
        attempts.append(fn)
        if len(attempts) <= len(errors):
            raise errors[len(attempts) - 1]
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(holder, "_execute_write", wrapped)
    return attempts


@pytest.mark.parametrize("first_error", [
    StoreContention("database is locked"),
    WriterMutexTimeout("database is locked (in-process state.db writer mutex exceeded write patience)"),
    sqlite3.OperationalError("database is locked (another Hermes process held the state.db write lock)"),
], ids=["store-contention", "writer-mutex-timeout", "sqlite-locked"])
def test_receipt_recovers_from_injected_transient_contention(seeded, monkeypatch, first_error):
    _store, holder, epoch = seeded
    _fast_backoff(monkeypatch)
    attempts = _inject_write_errors(holder, monkeypatch, [first_error, StoreContention("busy")])

    payload = {"messages": [{"role": "user", "content": "survived contention"}]}
    result = mutate_worker_execution(holder, **ident(epoch, 1), operation="transcript.append", payload=payload)

    assert result["count"] == 1
    assert len(attempts) == 3  # two transient refusals then the committed receipt
    with holder._read_ctx() as conn:
        receipts = conn.execute(
            "SELECT sequence, result_json FROM worker_receipts WHERE execution_id=?", (EXECUTION,)).fetchall()
        messages = conn.execute("SELECT content FROM messages WHERE session_id=?", (SESSION,)).fetchall()
    assert [row[0] for row in receipts] == [1]
    assert [row[0] for row in messages] == ["survived contention"]

    # Exact replay stays idempotent after the contention: same result, no second row, no second message.
    assert mutate_worker_execution(holder, **ident(epoch, 1), operation="transcript.append",
                                   payload=payload) == result
    assert len(attempts) == 4
    with holder._read_ctx() as conn:
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE session_id=?", (SESSION,)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM worker_receipts WHERE execution_id=?", (EXECUTION,)).fetchone()[0] == 1


def test_receipt_succeeds_normally_without_contention(seeded):
    _store, holder, epoch = seeded
    result = mutate_worker_execution(
        holder, **ident(epoch, 1), operation="transcript.append",
        payload={"messages": [{"role": "user", "content": "no contention"}]})
    assert result["count"] == 1
    with holder._read_ctx() as conn:
        assert conn.execute("SELECT COUNT(*) FROM worker_receipts WHERE execution_id=?", (EXECUTION,)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE session_id=?", (SESSION,)).fetchone()[0] == 1


def test_receipt_raises_after_retry_budget_is_exhausted(seeded, monkeypatch):
    _store, holder, epoch = seeded
    _fast_backoff(monkeypatch)
    monkeypatch.setattr(_receipt, "_RECEIPT_CONTENTION_ATTEMPTS", 3)
    attempts = _inject_write_errors(
        holder, monkeypatch,
        [WriterMutexTimeout("database is locked (in-process state.db writer mutex exceeded write patience)")] * 5,
    )

    with pytest.raises(WriterMutexTimeout):
        mutate_worker_execution(
            holder, **ident(epoch, 1), operation="transcript.append",
            payload={"messages": [{"role": "user", "content": "never lands"}]})

    assert len(attempts) == 3
    with holder._read_ctx() as conn:
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE session_id=?", (SESSION,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM worker_receipts WHERE execution_id=?", (EXECUTION,)).fetchone()[0] == 0


@pytest.mark.parametrize("error,expected", [
    (AuthorityRefusal("invalid_params"), AuthorityRefusal),
    (DiskFull("database or disk is full"), DiskFull),
    (sqlite3.OperationalError("database or disk is full"), sqlite3.OperationalError),
    (RuntimeError("handler bug"), RuntimeError),
], ids=["refusal", "disk-full", "sqlite-full", "handler-bug"])
def test_receipt_does_not_retry_non_transient_errors(seeded, monkeypatch, error, expected):
    _store, holder, epoch = seeded
    _fast_backoff(monkeypatch)
    attempts = _inject_write_errors(holder, monkeypatch, [error])

    with pytest.raises(expected) as raised:
        mutate_worker_execution(
            holder, **ident(epoch, 1), operation="transcript.append",
            payload={"messages": [{"role": "user", "content": "x"}]})

    assert raised.value is error
    assert len(attempts) == 1


def test_receipt_contention_backoff_is_bounded_exponential_with_jitter(monkeypatch):
    monkeypatch.setattr(_receipt.random, "uniform", lambda lo, hi: hi)
    high = [_receipt._receipt_contention_backoff(n) for n in range(1, 7)]
    monkeypatch.setattr(_receipt.random, "uniform", lambda lo, hi: lo)
    low = [_receipt._receipt_contention_backoff(n) for n in range(1, 7)]

    assert high == [0.375, 0.75, 1.5, 3.0, 3.0, 3.0]
    assert low == [0.125, 0.25, 0.5, 1.0, 1.0, 1.0]
    assert all(lo < hi for lo, hi in zip(low, high))
