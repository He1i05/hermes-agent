"""Bulk session prunes commit in bounded batches so concurrent writers interleave
instead of starving behind a single multi-minute writer-mutex transaction, while
keeping multi-segment local conversations atomic for ``retire_prunable``."""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from hermes_cli import sessions_cmd
from hermes_cli.web_routers import sessions as web_sessions
from hermes_constants import get_hermes_home
from hermes_state import _SessionDB
from persistence.core.errors import DiskFull, StoreContention
from persistence.sqlite.housekeeping import maintenance as maint_mod
from session_retention import run_auto_prune_and_vacuum


def _old_session(sid: str, *, started_at: float, ended_at: float, parent_session_id: str | None = None) -> dict:
    payload = {
        "id": sid,
        "source": "cron",
        "started_at": started_at,
        "ended_at": ended_at,
        "end_reason": "completed",
        "model": "test-model",
        "messages": [{"role": "user", "content": f"msg {sid}", "timestamp": started_at}],
    }
    if parent_session_id is not None:
        payload["parent_session_id"] = parent_session_id
    return payload


def test_prune_sessions_chunks_writes_and_allows_concurrent_writers_to_interleave(backend, scope_a, tmp_path, monkeypatch):
    store = backend.open(scope_a)
    try:
        old = time.time() - 120 * 86400
        payloads = [_old_session(f"old-{i:03d}", started_at=old + i, ended_at=old + i + 1) for i in range(60)]
        assert store.maintenance.import_sessions(payloads).imported == 60

        monkeypatch.setattr(maint_mod, "_PRUNE_TX_BATCH", 15)

        holder = store.holder()
        real_execute_write = holder._execute_write
        write_calls = 0
        interleaved_ok = threading.Event()
        first_batch_done = threading.Event()
        resume_prune = threading.Event()

        def counted_write(fn, *args, **kwargs):
            nonlocal write_calls
            res = real_execute_write(fn, *args, **kwargs)
            write_calls += 1
            if write_calls == 1:
                first_batch_done.set()
                resume_prune.wait(timeout=5.0)
            return res

        monkeypatch.setattr(holder, "_execute_write", counted_write)

        prune_result = []

        def run_prune():
            prune_result.append(store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path)))

        pt = threading.Thread(target=run_prune)
        pt.start()
        try:
            assert first_batch_done.wait(timeout=5.0)
            # While prune is paused between batches, a concurrent writer acquires the mutex cleanly.
            store.maintenance.register_backend_heartbeat(
                backend_id="live-gw", pid=1234, started_at=time.time(), profile="default", host="h"
            )
            interleaved_ok.set()
        finally:
            resume_prune.set()
            pt.join(timeout=10.0)

        assert interleaved_ok.is_set()
        assert len(prune_result) == 1
        assert prune_result[0].count == 60
        # 4 delete batches (60 / 15) + 1 cleanup transaction = 5 write transactions (plus 1 heartbeat).
        assert write_calls >= 5
    finally:
        pass


def test_group_lineage_batches_keeps_multi_segment_conversations_together():
    conversations = {
        "seg-a": ("seg-a", "seg-b", "seg-c"),
        "seg-b": ("seg-a", "seg-b", "seg-c"),
        "seg-c": ("seg-a", "seg-b", "seg-c"),
    }
    ids = ["s0", "s1", "seg-a", "s2", "seg-b", "seg-c", "s3"]
    batches = maint_mod._group_lineage_batches(ids, conversations, batch_size=3)
    # All three segments must land in the SAME batch so retire_prunable sees the whole lineage.
    containing = [b for b in batches if any(x in b for x in ("seg-a", "seg-b", "seg-c"))]
    assert len(containing) == 1
    assert {"seg-a", "seg-b", "seg-c"}.issubset(set(containing[0]))
    assert sorted(x for b in batches for x in b) == sorted(ids)


def test_group_lineage_batches_keeps_parent_compression_chains_together():
    parents = {"s0": None, "s1": None, "anc": None, "mid": "anc", "leaf": "mid", "s2": None}
    batches = maint_mod._group_lineage_batches(
        ["s0", "s1", "anc", "s2", "mid", "leaf"], {}, parents=parents, batch_size=3
    )
    containing = [b for b in batches if any(x in b for x in ("anc", "mid", "leaf"))]
    assert len(containing) == 1
    assert {"anc", "mid", "leaf"}.issubset(set(containing[0]))


def test_prune_sessions_preserves_committed_ids_on_later_batch_contention(backend, scope_a, tmp_path, monkeypatch):
    import sqlite3

    store = backend.open(scope_a)
    old = time.time() - 120 * 86400
    payloads = [_old_session(f"p-{i:03d}", started_at=old + i, ended_at=old + i + 1) for i in range(30)]
    assert store.maintenance.import_sessions(payloads).imported == 30
    monkeypatch.setattr(maint_mod, "_PRUNE_TX_BATCH", 10)

    holder = store.holder()
    real_write = holder._execute_write
    calls = 0

    def fail_on_second_batch(fn, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise sqlite3.OperationalError("database is locked")
        return real_write(fn, *args, **kwargs)

    monkeypatch.setattr(holder, "_execute_write", fail_on_second_batch)
    result = store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path))
    assert result.count == 10
    assert len(result.deleted_ids) == 10


def test_prune_empty_ghost_sessions_clears_parent_ref_for_ordinary_child_and_keeps_compression_root(backend, scope_a, tmp_path, monkeypatch):
    store = backend.open(scope_a)
    old = time.time() - 3 * 86400
    payloads = [
        # Ordinary empty ghost whose surviving non-ghost child MUST be detached (parent_session_id = NULL).
        {"id": "ghost-parent", "source": "tui", "started_at": old, "ended_at": old + 1, "end_reason": "completed", "model": "m", "messages": []},
        {"id": "surviving-child", "source": "tui", "started_at": old + 2, "ended_at": old + 3, "end_reason": "completed", "model": "m", "parent_session_id": "ghost-parent", "messages": [{"role": "user", "content": "keep me", "timestamp": old + 2}]},
        # Empty compression root whose surviving continuation MUST keep the root alive.
        {"id": "comp-root", "source": "tui", "started_at": old, "ended_at": old + 1, "end_reason": "compression", "model": "m", "messages": []},
        {"id": "comp-cont", "source": "tui", "started_at": old + 2, "ended_at": old + 3, "end_reason": "completed", "model": "m", "parent_session_id": "comp-root", "messages": [{"role": "user", "content": "continued", "timestamp": old + 2}]},
    ]
    assert store.maintenance.import_sessions(payloads).imported == 4
    monkeypatch.setattr(maint_mod, "_PRUNE_TX_BATCH", 1)
    removed = store.maintenance.prune_empty_ghost_sessions(media_root=str(tmp_path))
    assert [str(x) for x in removed] == ["ghost-parent"]
    assert store.sessions.get("surviving-child").parent_session_id is None
    assert store.sessions.get("comp-root") is not None
    assert store.sessions.get("comp-cont").parent_session_id == "comp-root"


def _fail_second_write(store, monkeypatch, error):
    monkeypatch.setattr(maint_mod, "_PRUNE_TX_BATCH", 1)
    write = store.holder()._execute_write
    calls = 0

    def fail_once(fn, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise error
        return write(fn, *args, **kwargs)

    monkeypatch.setattr(store.holder(), "_execute_write", fail_once)


@pytest.mark.parametrize("count", [2, 1], ids=["later-batch", "cleanup"])
def test_auto_prune_retries_after_contention(backend, scope_a, tmp_path, monkeypatch, count):
    store = backend.open(scope_a)
    rows = [dict(_old_session(f"old-{i}", started_at=1, ended_at=2), system_prompt="shared")
            for i in range(count)]
    assert store.maintenance.import_sessions(rows).imported == count
    _fail_second_write(store, monkeypatch, sqlite3.OperationalError("database is locked"))

    def run():
        return run_auto_prune_and_vacuum(store, None, store_home=tmp_path, media_root=str(tmp_path))

    first = run()
    assert first["pruned"] == 1 and "error" not in first
    assert store.sessions.get("old-0") is None
    assert store.holder()._read_all("SELECT hash FROM system_prompts", [])
    assert store.state_meta.get("last_auto_prune") is None
    retry = run()
    assert not retry["skipped"] and retry["pruned"] == count - 1
    assert not store.holder()._read_all("SELECT hash FROM system_prompts", [])
    assert run()["skipped"]


@pytest.mark.parametrize("phase", ["batch", "cleanup", "media", "stale"])
def test_auto_prune_finishes_committed_deletes_on_error(backend, scope_a, tmp_path, monkeypatch, phase):
    store = backend.open(scope_a)
    rows = [_old_session("a", started_at=1, ended_at=2)]
    if phase == "batch":
        rows.append(_old_session("b", started_at=1, ended_at=2))
    if phase == "stale":
        rows[0].update(messages=[], ended_at=None, end_reason=None)
    assert store.maintenance.import_sessions(rows).imported == len(rows)
    for sid in ("a", "b"):
        (tmp_path / f"{sid}.jsonl").touch()
    hooks = []
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda name, **kw: hooks.append(kw["session_id"]))

    def fail(*args):
        raise sqlite3.OperationalError("database or disk is full")

    if phase == "media":
        monkeypatch.setattr("session_retention.collect_retired_media", fail)
    elif phase == "stale":
        def fail_after_reap(conn):
            if not conn.execute("SELECT 1 FROM sessions WHERE id='a'").fetchone():
                fail()

        monkeypatch.setattr(maint_mod, "_delete_unreferenced_system_prompts", fail_after_reap)
    else:
        _fail_second_write(store, monkeypatch, sqlite3.OperationalError("database or disk is full"))
    result = run_auto_prune_and_vacuum(store, None, store_home=tmp_path, media_root=str(tmp_path),
                                       sessions_dir=tmp_path)
    assert store.sessions.get("a") is None
    if phase == "batch":
        assert store.sessions.get("b") is not None
    assert not (tmp_path / "a.jsonl").exists()
    assert (tmp_path / "b.jsonl").exists()
    assert hooks == ["a"]
    if phase == "stale":
        assert result["reaped_open_empty"] == 1
    else:
        assert result["pruned"] == 1 and "full" in result["error"]


@pytest.mark.parametrize("sweep", ["prune_sessions", "prune_empty_ghost_sessions", "prune_stale_open_empty_sessions"])
def test_translated_failure_keeps_committed_ids(backend, scope_a, tmp_path, monkeypatch, sweep):
    store = backend.open(scope_a)
    rows = [dict(_old_session(sid, started_at=1, ended_at=2), messages=[]) for sid in ("a", "b")]
    for row in rows:
        if sweep == "prune_empty_ghost_sessions":
            row.update(source="tui")
        elif sweep == "prune_stale_open_empty_sessions":
            row.update(ended_at=None, end_reason=None)
    assert store.maintenance.import_sessions(rows).imported == 2
    _fail_second_write(store, monkeypatch, sqlite3.OperationalError("database or disk is full"))
    with pytest.raises(DiskFull) as caught:
        getattr(store.maintenance, sweep)(media_root=str(tmp_path))
    gone = tuple(sid for sid in ("a", "b") if store.sessions.get(sid) is None)
    assert len(gone) == 1
    assert getattr(caught.value, "committed_ids", ()) == gone


@pytest.mark.parametrize("count", [2, 1], ids=["later-batch", "cleanup"])
def test_cli_prune_finishes_committed_deletes_before_reraising_interrupt(
        backend, scope_a, monkeypatch, count):
    store = backend.open(scope_a)
    directory = get_hermes_home() / "sessions"
    directory.mkdir(exist_ok=True)
    rows = [_old_session(sid, started_at=1, ended_at=2) for sid in ("a", "b")[:count]]
    assert store.maintenance.import_sessions(rows).imported == count
    for sid in ("a", "b"):
        (directory / f"{sid}.jsonl").touch()
    interrupt = KeyboardInterrupt()
    _fail_second_write(store, monkeypatch, interrupt)
    hooks = []
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda name, **kw: hooks.append(kw["session_id"]))

    args = SimpleNamespace(older_than="90", dry_run=False, yes=True)
    with pytest.raises(KeyboardInterrupt) as caught:
        sessions_cmd._cmd_prune_or_archive(args, "prune", persistence=store)
    assert caught.value is interrupt
    assert getattr(interrupt, "committed_ids", ()) == ("a",)
    assert store.sessions.get("a") is None
    assert not (directory / "a.jsonl").exists()
    assert (directory / "b.jsonl").exists()
    assert hooks == ["a"]


@pytest.mark.parametrize("consumer", ["auto", "cli", "web", "state"])
def test_partial_prune_preserves_primary_error_when_cleanup_fails(
        backend, scope_a, tmp_path, monkeypatch, caplog, consumer):
    store = backend.open(scope_a)
    directory = get_hermes_home() / "sessions"
    directory.mkdir(exist_ok=True)
    rows = [_old_session(sid, started_at=1, ended_at=2) for sid in ("a", "b")]
    assert store.maintenance.import_sessions(rows).imported == 2
    for sid in ("a", "b"):
        (directory / f"{sid}.jsonl").touch()
    _fail_second_write(store, monkeypatch, sqlite3.OperationalError("database or disk is full"))

    def fail_collection(*args):
        raise StoreContention("database is locked")

    monkeypatch.setattr("session_retention.collect_retired_media", fail_collection)
    if consumer == "auto":
        result = run_auto_prune_and_vacuum(store, None, store_home=tmp_path, media_root=str(tmp_path),
                                           sessions_dir=directory)
        assert result["pruned"] == 1
        assert result["error"] == "database or disk is full"
        assert store.state_meta.get("last_auto_prune") is None
    else:
        monkeypatch.setattr(web_sessions, "_profile_store", lambda *a, **kw: nullcontext(store))
        args = SimpleNamespace(older_than="90", dry_run=False, yes=True)
        db = SimpleNamespace(_store=store, _enter=lambda: None, _leave=lambda: None)
        calls = {
            "cli": lambda: sessions_cmd._cmd_prune_or_archive(args, "prune", persistence=store),
            "web": lambda: web_sessions._prune_sessions(web_sessions.SessionPrune(dry_run=False)),
            "state": lambda: _SessionDB.prune_sessions(db, sessions_dir=directory),
        }
        with pytest.raises(DiskFull) as caught:
            calls[consumer]()
        assert getattr(caught.value, "committed_ids", ()) == ("a",)
    assert store.sessions.get("a") is None and store.sessions.get("b") is not None
    assert not (directory / "a.jsonl").exists()
    assert (directory / "b.jsonl").exists()
    assert "database is locked" in caplog.text


# A batch's transaction time scales with its row count (5 ms per deleted session): the old
# 200-row batch (~1.0 s) outlasts the 0.6 s writer patience; a 75-row batch (~0.375 s) plus the
# between-batch yield does not.
_PRUNE_TEST_ROWS = 300
_PRUNE_TEST_PER_ROW_S = 0.005
_PRUNE_TEST_WRITER_PATIENCE_S = 0.6


def _slow_prune_batches(monkeypatch):
    """Make each prune transaction hold the writer mutex for its row count; record batch sizes."""
    real_retire = maint_mod.retire_prunable
    batch_sizes: list[int] = []
    first_batch_started = threading.Event()

    def slow_retire(conn, ids, **kwargs):
        batch_sizes.append(len(ids))
        if len(batch_sizes) == 1:
            first_batch_started.set()
        time.sleep(_PRUNE_TEST_PER_ROW_S * len(ids))  # health: allow HX013 -- the long-held prune transaction IS the behavior under test
        return real_retire(conn, ids, **kwargs)

    monkeypatch.setattr(maint_mod, "retire_prunable", slow_retire)
    return batch_sizes, first_batch_started


def _start_prune(store, tmp_path, first_batch_started):
    outcome, errors = [], []

    def run():
        try:
            outcome.append(store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path)))
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert first_batch_started.wait(timeout=10.0), "prune never entered its first batch"
    return thread, outcome, errors


def _old_rows(count: int) -> list[dict]:
    old = time.time() - 120 * 86400
    return [_old_session(f"old-{i:04d}", started_at=old + i, ended_at=old + i + 1) for i in range(count)]


def test_prune_sessions_yields_to_a_contending_writer_between_bounded_batches(
        backend, scope_a, tmp_path, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    now = time.time()
    old = time.time() - 120 * 86400
    eligible = _old_rows(_PRUNE_TEST_ROWS)
    recent = _old_session("recent-ended", started_at=now - 100, ended_at=now - 10)
    open_row = dict(_old_session("still-open", started_at=now - 100, ended_at=now - 10),
                    ended_at=None, end_reason=None)
    pinned = dict(_old_session("pinned-old", started_at=old, ended_at=old + 1), pinned=True)
    assert store.maintenance.import_sessions(eligible + [recent, open_row, pinned]).imported == len(eligible) + 3

    monkeypatch.setattr(type(holder), "_WRITE_PATIENCE_S", _PRUNE_TEST_WRITER_PATIENCE_S)
    batch_sizes, first_batch_started = _slow_prune_batches(monkeypatch)
    prune_thread, outcome, errors = _start_prune(store, tmp_path, first_batch_started)
    try:
        # A plain store writer (no receipt retry) contends for the writer mutex and must succeed
        # during a between-batch yield, within its own patience, as gateway admission's write does.
        store.maintenance.register_backend_heartbeat(
            backend_id="gateway-contender", pid=4321, started_at=now, last_heartbeat=now,
            profile="default", host="h")
    finally:
        prune_thread.join(timeout=30.0)

    assert not prune_thread.is_alive()
    assert not errors, errors
    assert len(outcome) == 1 and outcome[0].count == len(eligible)
    assert batch_sizes and max(batch_sizes) <= 100, batch_sizes
    assert len(batch_sizes) >= 3 and sum(batch_sizes) == len(eligible), batch_sizes
    with holder._read_ctx() as conn:
        remaining = {row[0] for row in conn.execute("SELECT id FROM sessions")}
        assert remaining == {"recent-ended", "still-open", "pinned-old"}, remaining
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE session_id LIKE 'old-%'").fetchone()[0] == 0
        assert conn.execute("SELECT 1 FROM gateway_heartbeats WHERE backend_id='gateway-contender'").fetchone()


def test_worker_receipt_succeeds_during_a_long_prune(backend, scope_a, tmp_path, monkeypatch):
    from persistence.sqlite.workers._receipt import mutate_worker_execution
    from tests.persistence_sqlite.workers._support import ident, seed_store

    store = backend.open(scope_a)
    epoch = seed_store(store)
    holder = store.holder()
    eligible = _old_rows(_PRUNE_TEST_ROWS)
    assert store.maintenance.import_sessions(eligible).imported == len(eligible)

    monkeypatch.setattr(holder, "_TRANSCRIPT_WRITE_PATIENCE_S", _PRUNE_TEST_WRITER_PATIENCE_S)
    batch_sizes, first_batch_started = _slow_prune_batches(monkeypatch)
    prune_thread, outcome, errors = _start_prune(store, tmp_path, first_batch_started)
    try:
        result = mutate_worker_execution(
            holder, **ident(epoch, 1), operation="transcript.append",
            payload={"messages": [{"role": "user", "content": "receipt during prune"}]})
    finally:
        prune_thread.join(timeout=30.0)

    assert not prune_thread.is_alive()
    assert not errors, errors
    assert result["count"] == 1
    assert len(outcome) == 1 and outcome[0].count == len(eligible)
    assert batch_sizes and max(batch_sizes) <= 100 and sum(batch_sizes) == len(eligible), batch_sizes
    transcript = store.messages.read_transcript(ident(epoch, 1)["session_id"])
    assert [row.content for row in transcript] == ["receipt during prune"]
