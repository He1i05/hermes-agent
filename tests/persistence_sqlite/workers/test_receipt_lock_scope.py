"""Lock scope of the worker receipt transaction (writer-mutex starvation fixes).

``apply_worker_receipt`` used to parse a payload of up to 64 MiB inside the write callback (under
the writer mutex), serialize the result two to three times, and re-touch already-retired receipts
at ``execution.finish``. The transaction still stores byte-identical ``result_json``, keeps the
wire's paged-annotations contract, and rolls the handler's rows back on ``receipt_result_too_large``.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.conversation._store import messages as messages_store
from persistence.sqlite.workers import _receipt
from persistence.sqlite.workers._receipt import apply_worker_receipt, mutate_worker_execution, wire_result
from tests.persistence_sqlite.workers._support import EXECUTION, SESSION, ident, seed_store


@pytest.fixture
def seeded(backend, scope_a):
    store = backend.open(scope_a)
    holder = store.holder()
    epoch = seed_store(store)
    return store, holder, epoch


def test_payload_is_parsed_before_the_writer_mutex(seeded, monkeypatch):
    _store, holder, epoch = seeded
    real_json = _receipt.json
    seen = []

    class SpyJson:
        def loads(self, raw, *args, **kwargs):
            seen.append((raw, holder._lock.locked()))
            return real_json.loads(raw, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(real_json, name)

    monkeypatch.setattr(_receipt, "json", SpyJson())
    result = mutate_worker_execution(
        holder, **ident(epoch, 1), operation="transcript.append",
        payload={"messages": [{"role": "user", "content": "hello"}]})

    assert result["count"] == 1
    payload_calls = [(raw, locked) for raw, locked in seen if '"messages"' in raw]
    assert payload_calls, "the payload JSON was never parsed through the receipt module"
    assert all(locked is False for _raw, locked in payload_calls), (
        "the payload was parsed while the writer mutex was held")


def test_paged_result_serializes_the_stored_result_once(seeded, monkeypatch):
    _store, holder, epoch = seeded
    monkeypatch.setattr(_receipt, "RECEIPT_ANNOTATION_PAGE_BYTES", 200)
    annotations = [{"row_id": i, "message_uid": f"u{i}", "digest": "d" * 40} for i in range(20)]
    result = {"value": 1, "annotations": annotations}

    real_json = _receipt.json
    dumps_calls = []

    class SpyJson:
        def loads(self, *args, **kwargs):
            return real_json.loads(*args, **kwargs)

        def dumps(self, obj, *args, **kwargs):
            dumps_calls.append(obj)
            return real_json.dumps(obj, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(real_json, name)

    monkeypatch.setattr(_receipt, "json", SpyJson())
    handlers = {"test.history": lambda _holder, _conn, _sid, _payload: result}
    returned = apply_worker_receipt(holder, **ident(epoch, 1), operation="test.history", payload={},
                                    handlers=handlers)

    assert returned == result
    # The stored ``result_json`` is serialized exactly once (one encode of the result object).
    assert sum(1 for obj in dumps_calls if obj is result) == 1
    row = holder._read_one(
        "SELECT result_json FROM worker_receipts WHERE execution_id=? AND sequence=?", (EXECUTION, 1))
    assert row[0] == real_json.dumps(result, ensure_ascii=True, allow_nan=False)
    assert json.loads(row[0]) == result
    # The wire payload keeps the paged-annotations shape (and is much smaller than the inline list).
    expected_wire = {**{k: v for k, v in result.items() if k != "annotations"},
                     "annotation_pages": len(_receipt._split_pages(annotations)),
                     "annotation_count": len(annotations)}
    assert wire_result(result, "test.history") == expected_wire


def test_receipt_result_too_large_rolls_back_handler_rows(seeded, monkeypatch):
    _store, holder, epoch = seeded
    monkeypatch.setattr(_receipt, "RECEIPT_RESULT_MAX_BYTES", 50)

    with pytest.raises(AuthorityRefusal) as caught:
        mutate_worker_execution(
            holder, **ident(epoch, 1), operation="transcript.append",
            payload={"messages": [{"role": "user", "content": "x" * 200}]})

    assert caught.value.reason == "receipt_result_too_large"
    with holder._read_ctx() as conn:
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE session_id=?", (SESSION,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM worker_receipts WHERE execution_id=?", (EXECUTION,)).fetchone()[0] == 0
        row = conn.execute("SELECT status, last_sequence FROM worker_executions WHERE execution_id=?",
                           (EXECUTION,)).fetchone()
    assert tuple(row) == ("registered", 0), "the refused receipt consumed the sequence"


def test_compact_skips_retired_marker_and_finish_compacts_a_live_receipt(seeded):
    _store, holder, epoch = seeded
    handlers = {
        "test.history": lambda _holder, _conn, _sid, _payload: {
            "messages": [{"role": "assistant", "content": "whole transcript"}]},
        "test.context": lambda _holder, _conn, _sid, _payload: {"session": {"id": SESSION}},
        "test.already_retired": lambda _holder, _conn, _sid, _payload: {"retired": True},
    }
    apply_worker_receipt(holder, **ident(epoch, 1), operation="test.history", payload={}, handlers=handlers)
    apply_worker_receipt(holder, **ident(epoch, 2), operation="test.context", payload={}, handlers=handlers)
    apply_worker_receipt(holder, **ident(epoch, 3), operation="test.already_retired", payload={},
                         handlers=handlers)

    statements = []
    holder._conn.set_trace_callback(statements.append)
    try:
        mutate_worker_execution(holder, **ident(epoch, 4), operation="execution.finish", payload={})
    finally:
        holder._conn.set_trace_callback(None)

    rows = holder._read_all(
        "SELECT sequence, result_json FROM worker_receipts WHERE execution_id=? ORDER BY sequence", (EXECUTION,))
    by_sequence = {row[0]: row[1] for row in rows}
    marker = json.dumps({"retired": True})
    assert by_sequence[1] == marker, "the live messages receipt was not compacted at execution.finish"
    assert by_sequence[2] == marker, "the live session receipt was not compacted at execution.finish"
    assert by_sequence[3] == marker, "the already-retired receipt was rewritten"
    updates = [sql for sql in statements
               if "UPDATE worker_receipts SET result_json" in sql and "json_valid" in sql]
    assert updates, "the finish did not run the terminal receipt compaction UPDATE"
    assert all("result_json !=" in sql and "retired" in sql for sql in updates), (
        "the compaction UPDATE no longer skips the retired marker")


def test_a_retried_write_attempt_gets_a_fresh_handler_payload(seeded, monkeypatch):
    """The hoisted parse must not hand a retried attempt the rolled-back attempt's mutation.

    Handlers stamp row state onto the payload dicts they receive; ``_execute_write`` replays its
    callback on a lock error, so each attempt needs its own payload object.
    """
    _store, holder, epoch = seeded
    payload = {"messages": [{"role": "user", "content": "retry me"}]}
    seen = []

    def handler(_holder, _conn, _sid, given):
        seen.append("_row_id" in given["messages"][0])
        if len(seen) == 1:
            given["messages"][0]["_row_id"] = 999  # what a rolled-back insert leaves behind
            raise sqlite3.OperationalError("database is locked")
        return {"count": len(given["messages"])}

    monkeypatch.setattr(holder, "_sleep_before_write_retry", lambda *_deadline: True)
    result = apply_worker_receipt(holder, **ident(epoch, 1), operation="test.retry", payload=payload,
                                  handlers={"test.retry": handler})

    assert seen == [False, False], "the retried attempt inherited the first attempt's payload stamps"
    assert result == {"count": 1}


def test_transcript_append_retry_does_not_reuse_rolled_back_row_stamps(seeded, monkeypatch):
    """A real ``transcript.append`` replayed after a lock error inserts its rows once, unstamped."""
    _store, holder, epoch = seeded
    real_append = messages_store._append_messages_in_transaction
    attempts = []

    def flaky_append(*args, **kwargs):
        messages = args[3]
        attempts.append(bool(messages) and "_row_id" in messages[0])
        count = real_append(*args, **kwargs)
        if len(attempts) == 1:
            raise sqlite3.OperationalError("database is locked")
        return count

    monkeypatch.setattr(messages_store, "_append_messages_in_transaction", flaky_append)
    monkeypatch.setattr(holder, "_sleep_before_write_retry", lambda *_deadline: True)
    result = mutate_worker_execution(
        holder, **ident(epoch, 1), operation="transcript.append",
        payload={"messages": [{"role": "user", "content": "hello retry"}]})

    assert result["count"] == 1
    assert attempts == [False, False], "the replayed attempt was handed the rolled-back row stamp"
    with holder._read_ctx() as conn:
        rows = conn.execute("SELECT content FROM messages WHERE session_id=?", (SESSION,)).fetchall()
    assert [row[0] for row in rows] == ["hello retry"]
