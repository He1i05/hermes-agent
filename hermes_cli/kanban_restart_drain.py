"""Restart-safe kanban drain: stop admitting cards, let in-flight workers finish, requeue.

A planned gateway stop (SIGTERM, `systemctl --user restart hermes-gateway`, `hermes update`)
interrupts every in-flight turn (`agent.restart_drain_timeout` defaults to 0). A chat turn
survives that - the next message resumes the session - but a kanban worker does not: the
dispatcher's post-restart crash sweep found the card still ``running``, could not reach its
owner, and booked the loss as ``crashed`` / ``owner admission interrupted``. In the 2026-12-29
48h audit 12 of 23 crash records were that class, clustered on four gateway restarts, and
each one charged ``consecutive_failures`` plus a respawn-guard cooldown for a loss the card
never caused.

Two halves, both here so `gateway/run_shutdown.py` and `kanban_db_dispatch.py` share one
definition of "the gateway is draining":

* :func:`begin_shutdown_drain` closes kanban admission for the rest of the process; the
  dispatcher's spawn gate (:func:`kanban_db_dispatch._tick_spawn_budget`) reads
  :func:`shutdown_drain_active` and pauses spawning instead of starting a worker that a
  stop will kill a second later.
* :func:`drain_kanban_workers_for_shutdown` waits ``kanban.shutdown_drain_grace_seconds`` for
  host-local ``running`` cards to finish, then :func:`requeue_inflight_running_tasks` writes
  the survivors back to ``ready`` / ``review`` with outcome ``requeued_on_restart`` -
  ``consecutive_failures`` and ``last_failure_error`` untouched, so the next gateway
  dispatches the card again with its retry budget intact.

The grace window is bounded twice: by the configured value and by what the stop watchdog leash
has left (``watchdog_delay - elapsed - cleanup reserve``). The kanban wait is a new phase
*after* the turn drain already spent up to ``restart_drain_timeout``, so it never borrows that
timeout as a floor - a floor would spend the watchdog leash twice and let the supervisor's
hard exit beat the requeue write.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
import time
from typing import Iterable, Optional

from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_connect as _kbc

logger = logging.getLogger(__name__)

SHUTDOWN_REQUEUE_OUTCOME = "requeued_on_restart"
SHUTDOWN_REQUEUE_REASON = "gateway_shutdown"
DEFAULT_SHUTDOWN_DRAIN_GRACE_SECONDS = 30.0
# Same reserve the cron drain holds back for post-drain work (interrupt agents, kill
# subprocesses, disconnect adapters): waiting past it trades a clean requeue for a SIGKILL.
CLEANUP_RESERVE_S = 10.0
_POLL_INTERVAL_S = 0.5

_draining = threading.Event()


def begin_shutdown_drain() -> None:
    """Close kanban admission for the rest of this process. Idempotent."""
    _draining.set()


def end_shutdown_drain() -> None:
    """Re-open admission. Only for tests and an aborted stop; a real stop exits."""
    _draining.clear()


def shutdown_drain_active() -> bool:
    """True once a stop has begun: no new card work may be admitted."""
    return _draining.is_set()


def shutdown_drain_grace_seconds(kanban_cfg: Optional[dict] = None) -> float:
    """``kanban.shutdown_drain_grace_seconds`` (default 30s; 0 = requeue without waiting)."""
    cfg = kanban_cfg
    if cfg is None:
        try:
            from hermes_cli.config import load_config

            loaded = load_config()
        except Exception:  # config trouble must fall back to the default grace, never block a stop
            logger.debug("kanban shutdown drain: config load failed; using the default grace", exc_info=True)
            loaded = None
        cfg = loaded.get("kanban", {}) if isinstance(loaded, dict) else {}
    raw = cfg.get("shutdown_drain_grace_seconds", DEFAULT_SHUTDOWN_DRAIN_GRACE_SECONDS)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_SHUTDOWN_DRAIN_GRACE_SECONDS
    return max(0.0, min(value, 3600.0))


def resolve_kanban_drain_budget(
    grace_seconds: float, *, watchdog_delay: float, elapsed: float = 0.0,
    cleanup_reserve_s: float = CLEANUP_RESERVE_S,
) -> float:
    """Seconds the stop may still wait for in-flight kanban workers.

    ``kanban.shutdown_drain_grace_seconds`` capped by what the watchdog leash has left after
    ``elapsed`` minus ``cleanup_reserve_s``: the watchdog hard-exits at ``watchdog_delay``, so
    a wait past the leash swaps a clean requeue for a SIGKILL mid-write. The kanban wait is a
    new phase after the turn drain (which already spent up to ``restart_drain_timeout``), so
    there is no drain-timeout floor; 0 returns immediately.
    """
    grace = max(float(grace_seconds), 0.0)
    ceiling = max(float(watchdog_delay), 0.0) - max(float(elapsed), 0.0) - max(float(cleanup_reserve_s), 0.0)
    return min(grace, max(ceiling, 0.0))


def count_inflight_running_tasks(conn: sqlite3.Connection, *, host_prefix: Optional[str] = None) -> int:
    """Cards on this host's worker lane still marked ``running`` (the drain's wait condition)."""
    prefix = _kb._host_prefix() if host_prefix is None else host_prefix
    row = conn.execute(
        "SELECT COUNT(*) FROM tasks WHERE status = 'running' AND claim_lock LIKE ?",
        (f"{prefix}%",),
    ).fetchone()
    return int(row[0]) if row else 0


def requeue_inflight_running_tasks(
    conn: sqlite3.Connection,
    *,
    reason: str = SHUTDOWN_REQUEUE_REASON,
    host_prefix: Optional[str] = None,
    grace_seconds: Optional[float] = None,
    now: Optional[int] = None,
) -> list[str]:
    """Write every host-local ``running`` card back to its resumable phase.

    The run closes with outcome ``requeued_on_restart``, never ``crashed``:
    ``consecutive_failures`` and ``last_failure_error`` stay as they were (only
    ``_record_task_failure`` charges retry budget and starts the respawn-guard cooldown, and
    a planned restart is neither a crash nor the card's fault). The closed run keeps
    ``worker_pid`` / ``worker_started_at`` so :func:`kanban_db_dispatch.reap_terminal_workers`
    can still end a worker that outlives its own requeue.

    A reviewer run goes back to ``review`` (via the single ``_retry_status_for_run`` rule),
    a re-gated child to ``todo``. The ``status = 'running' AND claim_lock IS ?`` CAS is the
    ownership test: another host's card (the Acer overflow lane) is never touched, and a
    second call after a double signal finds nothing left to do.
    """
    prefix = _kb._host_prefix() if host_prefix is None else host_prefix
    stamp = int(time.time()) if now is None else int(now)
    requeued: list[str] = []
    with _kb.write_txn(conn):
        rows = conn.execute(
            "SELECT id, assignee, claim_lock, worker_pid, worker_started_at, current_run_id, "
            "consecutive_failures, started_at FROM tasks "
            "WHERE status = 'running' AND claim_lock LIKE ?",
            (f"{prefix}%",),
        ).fetchall()
        for row in rows:
            task_id = row["id"]
            lock = row["claim_lock"]
            run_id = _kb._row_get(row, "current_run_id")
            retry_status = _kb._retry_status_for_run(conn, task_id, run_id)
            if retry_status == "ready":
                retry_status = _kb._landing_status_after_parents(conn, task_id)
            cur = conn.execute(
                "UPDATE tasks SET status = ?, claim_lock = NULL, claim_expires = NULL, "
                "worker_pid = NULL, worker_started_at = NULL "
                "WHERE id = ? AND status = 'running' AND claim_lock IS ?",
                (retry_status, task_id, lock),
            )
            if cur.rowcount != 1:
                continue
            run = (
                conn.execute(
                    "SELECT started_at, profile FROM task_runs WHERE id = ?", (int(run_id),),
                ).fetchone()
                if run_id is not None else None
            )
            attempt = conn.execute(
                "SELECT COUNT(*) FROM task_runs WHERE task_id = ?", (task_id,),
            ).fetchone()[0]
            payload = {
                "reason": reason,
                "requeue_status": retry_status,
                "assignee": _kb._row_get(row, "assignee"),
                "claim_lock": lock,
                "worker_pid": _kb._row_get(row, "worker_pid"),
                "worker_started_at": _kb._row_get(row, "worker_started_at"),
                "run_id": run_id,
                "run_started_at": _kb._row_get(run, "started_at"),
                "run_profile": _kb._row_get(run, "profile"),
                "attempt": int(attempt),
                "consecutive_failures": _kb._row_get(row, "consecutive_failures"),
                "started_at": _kb._row_get(row, "started_at"),
                "requeued_at": stamp,
                "grace_seconds": grace_seconds,
            }
            ended = _kb._end_run(
                conn, task_id, outcome=SHUTDOWN_REQUEUE_OUTCOME, status=SHUTDOWN_REQUEUE_OUTCOME,
                metadata=dict(payload),
            )
            _kb._append_event(conn, task_id, SHUTDOWN_REQUEUE_OUTCOME, payload, run_id=ended)
            requeued.append(task_id)
    if requeued:
        _kb._log.info(
            "kanban: requeued %d card(s) on restart (%s): %s — no failure charged",
            len(requeued), reason, ", ".join(requeued),
        )
    return requeued


# --- gateway entry point ---------------------------------------------------------------


def _board_slugs() -> list[str]:
    """Every live board slug; the gateway dispatches across all of them."""
    with _kb.pin_first_board_resolution():
        boards = _kb.list_boards(include_archived=False)
    slugs = [b.get("slug") or _kb.DEFAULT_BOARD for b in boards]
    return slugs or [_kb.DEFAULT_BOARD]


def _count_pending(slugs: Iterable[str]) -> int:
    """In-flight host-local kanban cards across *slugs*, read-only (no migrations on a stop)."""
    pending = 0
    for slug in slugs:
        with _kb.pin_first_board_resolution():
            path = _kb.kanban_db_path(board=slug)
        if not path.exists():
            continue
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)
        except sqlite3.Error:
            continue
        try:
            pending += count_inflight_running_tasks(conn)
        except sqlite3.Error:
            continue
        finally:
            conn.close()
    return pending


def _requeue_pending(slugs: Iterable[str], *, reason: str, grace_seconds: float) -> list[str]:
    requeued: list[str] = []
    for slug in slugs:
        with _kb.pin_first_board_resolution():
            conn = _kbc.connect(board=slug)
        try:
            requeued.extend(
                requeue_inflight_running_tasks(conn, reason=reason, grace_seconds=grace_seconds)
            )
        except sqlite3.Error as exc:
            _kb._log.warning("kanban restart drain: board %s requeue failed: %s", slug, exc)
        finally:
            conn.close()
    return requeued


async def drain_kanban_workers_for_shutdown(
    *,
    grace_seconds: float,
    reason: str = SHUTDOWN_REQUEUE_REASON,
    poll_interval: float = _POLL_INTERVAL_S,
    board_slugs: Optional[Iterable[str]] = None,
) -> list[str]:
    """Wait up to ``grace_seconds`` for in-flight cards to finish, then requeue the survivors.

    Returns the requeued task ids (empty when everything finished inside the window, or when
    nothing was running). Blocking sqlite work runs on a thread: the workers being waited on
    end their turn on this same event loop, so it must stay responsive while we poll.
    """
    slugs = list(_board_slugs() if board_slugs is None else board_slugs)
    if grace_seconds > 0.0:
        deadline = time.monotonic() + grace_seconds
        while True:
            if await asyncio.to_thread(_count_pending, slugs) == 0:
                return []
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            await asyncio.sleep(min(max(poll_interval, 0.01), remaining))
    return await asyncio.to_thread(
        _requeue_pending, slugs, reason=reason, grace_seconds=grace_seconds,
    )
