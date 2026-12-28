"""SessionDB write phases: local mutex patience and post-commit maintenance."""
from contextlib import contextmanager
import logging
import sqlite3
import sys
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger("hermes_state")

# One holder line per database per window: under a real stall every queued writer times out at
# once, and N identical lines would bury the one that names the holder.
_OWNER_LOG_INTERVAL_S = 30.0
_owner_log_lock = threading.Lock()
_owner_logged_at: dict[str, float] = {}


class WriterMutexTimeout(sqlite3.OperationalError):
    """The local writer is busy, not a damaged database or a provider failure.

    Carries SQLITE_BUSY so every caller that retries or defers on lock contention
    (``is_sqlite_lock_error``, ``classify_persistence_error`` -> ``"locked"``) treats it the same
    way; the type and the ``in-process`` wording tell it apart from a foreign SQLite writer, which
    surfaces as the ``another Hermes process held the state.db write lock`` error instead."""

    def __init__(self, message: str):
        super().__init__(message)
        self.sqlite_errorcode = sqlite3.SQLITE_BUSY
        self.sqlite_errorname = "SQLITE_BUSY"


_WRAPPER_NAMES = frozenset({"_write_sql", "_write_rowcount"})


def write_site(fn):
    """Where this write comes from, as code objects (no frame: locals are never retained): the
    caller of ``_execute_write`` (or of the generic ``_write_sql``/``_write_rowcount`` wrappers)
    and the write callback. Formatted only when a waiter has to name the holder."""
    caller = None
    try:
        frame = sys._getframe(2)  # 0: here, 1: _execute_write, 2: its caller
        if frame.f_code.co_name in _WRAPPER_NAMES and frame.f_back is not None:
            frame = frame.f_back
        caller = frame.f_code
    except ValueError:  # call stack shallower than expected: the callback alone names the write
        frame = None
    finally:
        frame = None
    return caller, getattr(fn, "__code__", None)


_READ_WRAPPER_NAMES = frozenset({"_read_ctx", "_read_ctx_gen", "_read_ctx_with_timeout", "__enter__", "_query_one", "_query_all", "_read_sql", "_read_one", "_read_all", "_read_retrying_ioerr"})


def read_site():
    """Where a writer-lock fallback read comes from, as a ``(caller, None)`` code-object tuple
    (same shape as ``write_site``; no frames retained)."""
    caller = None
    frame = None
    try:
        frame = sys._getframe(1)
        while frame is not None and frame.f_code.co_name in _READ_WRAPPER_NAMES:
            frame = frame.f_back
        if frame is not None:
            caller = frame.f_code
    except ValueError:
        caller = None
    finally:
        frame = None
    return caller, None


def _describe_code(code) -> str:
    module = (getattr(code, "co_filename", "") or "?").rsplit("/", 1)[-1].removesuffix(".py")
    return f"{module}:{getattr(code, 'co_qualname', None) or getattr(code, 'co_name', '?')}"


def describe_site(site) -> str:
    """``module:qualname`` of the recorded caller (and callback): code locations, never arguments."""
    if not isinstance(site, tuple):
        return "?"
    caller, callback = site
    parts = [_describe_code(code) for code in (caller, callback) if code is not None]
    return " -> ".join(parts) or "?"


@contextmanager
def writer_mutex_until(lock, deadline, *, db=None, site=None, warn_on_timeout: bool = True):
    """Do not let an observation or lease renewal queue forever behind another writer.

    With ``db``, the holder (thread name, write callback, acquire time) is recorded on
    ``db._writer_owner`` while held, so a refused waiter can name it. Only code locations are
    recorded: no SQL, parameters or frame locals. ``warn_on_timeout=False`` is for a waiter that
    defers a refused write instead of failing it (a deferred activity stamp): it must not emit
    the holder WARNING for a write it is handing to the next transaction anyway.
    """
    if not lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
        if db is not None and warn_on_timeout:
            _log_writer_owner(db, site)
        raise WriterMutexTimeout(
            "database is locked (in-process state.db writer mutex exceeded write patience)"
        )
    if db is not None:
        db._writer_owner = (threading.current_thread().name, site, time.monotonic())
    try:
        yield
    finally:
        if db is not None:
            db._writer_owner = None
        lock.release()


def _log_writer_owner(db, waiter_site) -> None:
    """One rate-limited WARNING naming who holds the writer mutex a waiter just gave up on."""
    key = str(getattr(db, "db_path", "?"))
    now = time.monotonic()
    with _owner_log_lock:
        if now - _owner_logged_at.get(key, -_OWNER_LOG_INTERVAL_S) < _OWNER_LOG_INTERVAL_S:
            return
        _owner_logged_at[key] = now
    owner = getattr(db, "_writer_owner", None)
    if owner is None:
        holder = "an untracked holder (a read served on the writer connection, a checkpoint or maintenance)"
    else:
        name, site, since = owner
        holder = f"thread {name!r} in {describe_site(site)} (held for {now - since:.1f}s)"
    logger.warning(
        "%s: in-process writer mutex unavailable within write patience for %s on thread %r; held by %s. "
        "Not a foreign SQLite writer; the refused write is retried or deferred by its caller. "
        "Logged at most once per %.0fs per database.",
        getattr(getattr(db, "db_path", None), "name", key), describe_site(waiter_site),
        threading.current_thread().name, holder, _OWNER_LOG_INTERVAL_S,
    )


def maintain_after_commit(db):
    """Count committed writes and run due maintenance after releasing the writer mutex."""
    db._write_count += 1
    if db._write_count % db._CHECKPOINT_EVERY_N_WRITES == 0:
        db._maybe_wal_checkpoint()
    if db._write_count % db._FTS_MERGE_EVERY_N_WRITES == 0:
        db._try_incremental_merge_fts()


# Wall-clock cap on one incremental FTS merge pass: a pass runs only maintenance, so a long
# index must be converged over later cadences rather than keeping the writer mutex busy for
# minutes (the 2026-12-28 untracked-holder outage).
_FTS_MERGE_PASS_BUDGET_S = 2.0
# Distinguishes "stop this pass" from a command's own return value inside ``merge_fts_pass``.
_SKIP = object()


def merge_fts_pass(holder, *, max_pages: int, max_commands: int, present_tables: Callable,
                   site, pass_budget_s: Optional[float] = None) -> int:
    """Run bounded FTS5 ``'merge'`` commands against each index ``present_tables(holder)`` reports.

    Each command takes the writer mutex through :func:`writer_mutex_until` for itself and releases
    it before the next (recording ``holder._writer_owner`` as *site*), and the pass stops at
    ``_FTS_MERGE_PASS_BUDGET_S`` or when a busy writer keeps the mutex past the pass deadline:
    maintenance may skip a pass, never pin the store for minutes or fail an already-committed
    write. ``usermerge`` is lowered once per holder; progress is read from ``total_changes`` so
    the next cadence resumes from the stored index state. Returns commands executed."""
    budget = _FTS_MERGE_PASS_BUDGET_S if pass_budget_s is None else pass_budget_s
    deadline = time.monotonic() + max(0.0, budget)

    def _locked(action):
        """One short FTS action under a single writer-mutex grant; ``_SKIP`` when the pass is out
        of budget, the holder is closed or another writer holds the mutex past the deadline."""
        if time.monotonic() >= deadline:
            return _SKIP
        try:
            with writer_mutex_until(holder._lock, deadline, db=holder, site=site):
                conn = holder._conn
                if conn is None:
                    return _SKIP
                return action(conn)
        except WriterMutexTimeout:
            return _SKIP

    tables = _locked(lambda _conn: present_tables(holder))
    if tables is _SKIP:
        return 0
    executed = 0
    for tbl in tables:
        if not holder._fts_usermerge_floor_applied:
            if _locked(lambda conn, tbl=tbl: conn.execute(
                    f"INSERT INTO {tbl}({tbl}, rank) VALUES('usermerge', 2)")) is _SKIP:
                return executed
        for _ in range(max_commands):
            def _merge(conn, tbl=tbl):
                before = conn.total_changes
                conn.execute(f"INSERT INTO {tbl}({tbl}, rank) VALUES('merge', ?)", (max_pages,))
                return conn.total_changes - before
            delta = _locked(_merge)
            if delta is _SKIP:
                return executed
            executed += 1
            if delta < 2:
                break
    holder._fts_usermerge_floor_applied = True
    return executed
