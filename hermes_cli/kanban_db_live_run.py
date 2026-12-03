"""Live-run fences for kanban state transitions (defect 3 of t_8781e723).

A transition into ``scheduled``/``blocked``/``todo`` nulls the claim and closes the run
row. Landed while a worker still executes the card, it leaves a card whose status
disagrees with its run and strands the worker's own handoff -- the worker's
``complete``/``request_review`` then has no valid target state. This module is the
liveness authority for those fences (``live_run``, ``stranded_worker``,
``fence_live_run``), the audit writer for a forced override
(``record_forced_transition``), and the reporter/clearer for rows that already
disagree (``inconsistent_live_runs``, ``clear_stranded_run``).

``kanban_db`` imports this module in its bottom import block and re-exports the names
its callers use, so it must come last: the primitives every function here needs
(``_to_epoch``, ``write_txn``, ``_append_event``, the claim windows) are resolved
through the facade at call time (``_kb()``), never at import time.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any
from typing import Optional


def _kb():
    """The kanban_db facade, resolved at call time (it imports this module last)."""
    from hermes_cli import kanban_db

    return kanban_db


def _worker_alive(pid, started_at) -> bool:
    """PID + spawn-fingerprint liveness (see ``kanban_db_dispatch._worker_alive``)."""
    from hermes_cli.kanban_db_dispatch import _worker_alive as alive

    return alive(pid, started_at)


class LiveClaimError(ValueError):
    """``complete_task`` refused: the task is ``running`` under a live claim and
    the caller neither owns its run (``expected_run_id``) nor passed ``force``.
    Completing anyway would close the worker's run row underneath a process
    that is still executing. A ``ValueError`` so tool error handlers treat it
    as recoverable."""

    def __init__(self, task_id: str):
        super().__init__(
            f"{task_id} is running under a live worker claim; pass expected_run_id "
            "(worker ownership) or force=True (explicit operator override) instead "
            "of closing the live run"
        )


class LiveRunStrandedError(ValueError):
    """A status transition would orphan a run that is still executing its card.

    The sibling fence to :class:`LiveClaimError` (which guards ``complete`` and
    ``request_review``). ``schedule``/``block``/``unblock``/``promote`` null the
    claim and close the run row, so moving a card out from under a worker that is
    still alive and heartbeating leaves a card whose status disagrees with the run
    behind it — and the worker's own handoff then has no valid target state
    (defect 3 of t_8781e723). Only the run's own worker (``expected_run_id``) or an
    explicit ``force=True`` may land the transition; the override is recorded as a
    ``live_run_forced`` event so the history keeps the disagreement visible.
    """

    def __init__(
        self, task_id: str, *, action: str, run_id: int, worker_pid: int, state: str = "live",
        force_hint: bool = True,
    ):
        self.task_id = task_id
        self.action = action
        self.run_id = int(run_id)
        self.worker_pid = int(worker_pid)
        self.state = state
        if state == "stranded":
            doing = (f"run {self.run_id} was closed but worker pid {self.worker_pid} "
                     f"is still running this card")
        else:
            doing = f"run {self.run_id} is still live (worker pid {self.worker_pid}, heartbeat fresh)"
        if force_hint:
            tail = (f"or re-run with --force to {action} anyway (the override is recorded in "
                    f"the task's event history).")
        else:
            # Verbs with no override flag must not promise one (promote would put a SECOND
            # worker on the card; reclaim is the only way through).
            tail = f"then {action} again once it is gone."
        super().__init__(
            f"refusing to {action} {task_id}: {doing}. Wait for the worker to exit, stop it "
            f"first with `hermes kanban reclaim {task_id}`, {tail}"
        )


def _claim_is_live(trow) -> bool:
    """True when a ``running`` task's claim still protects a run: the worker process
    it spawned exists (PID + start-time fingerprint). A claim whose worker is gone,
    or a library/CLI claim that never spawned one, has no run to protect. TTL expiry
    is deliberately not consulted: ``reclaim_stale_tasks`` extends, not reclaims, the
    claim of a live worker, so the process is the liveness authority here too."""
    return bool(
        trow["status"] == "running"
        and trow["claim_lock"] is not None
        and trow["worker_pid"]
        and _worker_alive(trow["worker_pid"], trow["worker_started_at"])
    )


def live_run(conn: sqlite3.Connection, task_id: str, *, now: Optional[int] = None) -> Optional[dict]:
    """The open run still executing ``task_id``, or ``None``.

    "Live" is three facts together: an OPEN run row (``ended_at IS NULL``), a
    ``worker_pid`` that is still the process we spawned (PID + spawn-time
    fingerprint — see :func:`kanban_db_dispatch._worker_alive`), and a heartbeat
    inside ``_kb().DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS``. A dead PID, a recycled
    PID or a stale heartbeat is NOT live, so re-scheduling a crashed card keeps
    working (no false refusals).

    A run that has not heartbeated yet is only live while it is younger than one
    claim window (``_kb().DEFAULT_CLAIM_TTL_SECONDS``): the fresh-fork window must be
    protected, a run that never heartbeated at all is gone.
    """
    now = int(time.time()) if now is None else int(now)
    row = conn.execute(
        """
        SELECT t.status            AS status,
               t.current_run_id    AS current_run_id,
               t.worker_pid        AS task_pid,
               t.worker_started_at AS task_started,
               t.last_heartbeat_at AS task_hb,
               r.worker_pid        AS run_pid,
               r.worker_started_at AS run_started,
               r.last_heartbeat_at AS run_hb,
               r.started_at        AS run_open_at,
               r.ended_at          AS run_ended_at
          FROM tasks t
          LEFT JOIN task_runs r ON r.id = t.current_run_id
         WHERE t.id = ?
        """,
        (task_id,),
    ).fetchone()
    if row is None or row["current_run_id"] is None or row["run_ended_at"] is not None:
        return None
    # The run row is the record of THIS attempt; the task row is the denormalised
    # copy. Prefer the run's pid/fingerprint, fall back to the task's.
    pid = row["run_pid"] or row["task_pid"]
    started_at = row["run_started"] if row["run_pid"] else row["task_started"]
    if not pid or not _worker_alive(int(pid), started_at):
        return None

    beats = [hb for hb in (_kb()._to_epoch(row["task_hb"]), _kb()._to_epoch(row["run_hb"])) if hb is not None]
    heartbeat_at = max(beats) if beats else None
    if heartbeat_at is None:
        opened = _kb()._to_epoch(row["run_open_at"])
        if opened is None or (now - opened) > _kb().DEFAULT_CLAIM_TTL_SECONDS:
            return None
    elif (now - heartbeat_at) > _kb().DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS:
        return None

    return {
        "run_id": int(row["current_run_id"]),
        "worker_pid": int(pid),
        "status": row["status"],
        "last_heartbeat_at": heartbeat_at,
        "heartbeat_age_seconds": None if heartbeat_at is None else int(now - heartbeat_at),
    }


def stranded_worker(
    conn: sqlite3.Connection, task_id: str, *, now: Optional[int] = None,
    grace_seconds: Optional[int] = None,
) -> Optional[dict]:
    """A CLOSED run whose worker process is still executing ``task_id``.

    This is the residue of an orphaned transition (``schedule``/``block`` closed the
    run row while the worker lived on) or of a worker that outlived its own handoff.
    ``grace_seconds`` is the dispatcher's own defer window
    (``_kb().RECLAIM_DEFER_GRACE_SECONDS``): a run that closed moments ago is still
    finalising, not stranded, and ``reap_terminal_workers`` will end it.
    """
    now = int(time.time()) if now is None else int(now)
    if grace_seconds is None:
        grace_seconds = _kb().RECLAIM_DEFER_GRACE_SECONDS
    current_run_id = _kb()._current_run_id(conn, task_id)
    rows = conn.execute(
        "SELECT id, status, outcome, worker_pid, worker_started_at, last_heartbeat_at, ended_at "
        "  FROM task_runs WHERE task_id = ? AND worker_pid IS NOT NULL AND ended_at IS NOT NULL "
        " ORDER BY id DESC",
        (task_id,),
    ).fetchall()
    for row in rows:
        if current_run_id is not None and int(row["id"]) == int(current_run_id):
            continue  # the open run is :func:`live_run`'s business
        ended_at = _kb()._to_epoch(row["ended_at"])
        if ended_at is not None and (now - ended_at) < int(grace_seconds):
            continue
        pid = row["worker_pid"]
        if pid and _worker_alive(int(pid), row["worker_started_at"]):
            heartbeat_at = _kb()._to_epoch(row["last_heartbeat_at"])
            return {
                "run_id": int(row["id"]),
                "worker_pid": int(pid),
                "state": "stranded",
                "run_status": row["status"],
                "outcome": row["outcome"],
                "ended_at": ended_at,
                "heartbeat_age_seconds": None if heartbeat_at is None else int(now - heartbeat_at),
            }
    return None


def fence_live_run(
    conn: sqlite3.Connection, task_id: str, *, action: str,
    expected_run_id: Optional[int], force: bool, force_hint: bool = True,
) -> Optional[dict]:
    """Refuse a transition that would orphan a run still executing this card.

    Fences both shapes: an OPEN live run (:func:`live_run`) and a closed run whose
    worker process survives (:func:`stranded_worker`). Returns the snapshot ONLY
    when ``force=True`` overrode it (so the caller can record the
    ``live_run_forced`` event via :func:`record_forced_transition`); returns
    ``None`` for every other pass. The run's own worker (``expected_run_id`` == the
    live run) is handing its card over, so it passes silently. Anything else raises
    :class:`LiveRunStrandedError`.
    """
    snapshot = live_run(conn, task_id)
    if snapshot is None:
        stranded = stranded_worker(conn, task_id)
        if stranded is None:
            return None
        snapshot = {**stranded, "state": "stranded"}
    else:
        snapshot = {**snapshot, "state": "live"}
    if expected_run_id is not None and int(expected_run_id) == snapshot["run_id"]:
        return None
    if force:
        return snapshot
    raise LiveRunStrandedError(
        task_id, action=action, run_id=snapshot["run_id"],
        worker_pid=snapshot["worker_pid"], state=snapshot["state"], force_hint=force_hint,
    )


def record_forced_transition(
    conn: sqlite3.Connection, task_id: str, snapshot: Optional[dict], action: str,
) -> None:
    """Audit a ``--force`` that knowingly left a live/stranded worker behind (no-op on ``None``)."""
    if snapshot is None:
        return
    _kb()._append_event(conn, task_id, "live_run_forced", {
        "action": action,
        "state": snapshot.get("state", "live"),
        "run_id": snapshot["run_id"],
        "worker_pid": snapshot["worker_pid"],
        "heartbeat_age_seconds": snapshot.get("heartbeat_age_seconds"),
        "note": (
            f"operator forced {action} while run {snapshot['run_id']} still had a worker "
            f"executing this card (pid {snapshot['worker_pid']}); the process keeps running "
            f"and the dispatcher reaper will end it"
        ),
    }, run_id=snapshot["run_id"])


def inconsistent_live_runs(
    conn: sqlite3.Connection, *, now: Optional[int] = None,
    grace_seconds: Optional[int] = None,
) -> list[dict]:
    """Cards whose status disagrees with a run that is still executing them.

    The read-only half of the same invariant the transition fence enforces: a row
    that slipped through (before the fence existed, or via ``--force``) leaves a
    worker running this card although the card's status/``current_run_id`` say
    nothing is. Reported, never rewritten — ``clear_stranded_run`` is the explicit
    operator action that acknowledges the row with an event, and an acknowledged
    row is no longer reported (its run evidence stays for the dispatcher reaper,
    which ends the process).
    """
    now = int(time.time()) if now is None else int(now)
    if grace_seconds is None:
        grace_seconds = _kb().RECLAIM_DEFER_GRACE_SECONDS
    acknowledged = {
        (str(r["task_id"]), int(r["run_id"]))
        for r in conn.execute(
            "SELECT task_id, run_id FROM task_events "
            "WHERE kind = 'stranded_run_cleared' AND run_id IS NOT NULL"
        )
    }
    rows = conn.execute(
        """
        SELECT t.id AS id, t.status AS status, t.title AS title, t.assignee AS assignee,
               t.current_run_id AS current_run_id,
               r.id AS run_id, r.status AS run_status, r.outcome AS outcome,
               r.worker_pid AS worker_pid, r.worker_started_at AS worker_started_at,
               r.last_heartbeat_at AS last_heartbeat_at, r.ended_at AS ended_at
          FROM tasks t
          JOIN task_runs r ON r.task_id = t.id
         WHERE t.status != 'archived'
           AND r.worker_pid IS NOT NULL
         ORDER BY t.id, r.id
        """
    ).fetchall()
    found: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for row in rows:
        task_id, run_id = str(row["id"]), int(row["run_id"])
        if (task_id, run_id) in seen or (task_id, run_id) in acknowledged:
            continue
        open_run = row["ended_at"] is None
        if open_run and row["status"] == "running" and row["current_run_id"] == run_id:
            continue  # healthy: the card's own open run is executing it
        ended_at = _kb()._to_epoch(row["ended_at"])
        if not open_run and ended_at is not None and (now - ended_at) < int(grace_seconds):
            continue  # just closed: the worker is finalising, the reaper owns it
        pid = row["worker_pid"]
        if not pid or not _worker_alive(int(pid), row["worker_started_at"]):
            continue
        seen.add((task_id, run_id))
        heartbeat_at = _kb()._to_epoch(row["last_heartbeat_at"])
        found.append({
            "task_id": task_id,
            "status": row["status"],
            "title": row["title"],
            "assignee": row["assignee"],
            "run_id": run_id,
            "run_status": row["run_status"],
            "outcome": row["outcome"],
            "open_run": open_run,
            "worker_pid": int(pid),
            "ended_at": ended_at,
            "heartbeat_age_seconds": None if heartbeat_at is None else int(now - heartbeat_at),
        })
    return found


def clear_stranded_run(conn: sqlite3.Connection, task_id: str, run_id: int, *, reason: str) -> bool:
    """Close one leaked run row for an inconsistent card, with an audit event.

    Never silent: the ``stranded_run_cleared`` event records the operator's reason
    next to the run it closed, and that acknowledgement drops the row from
    :func:`inconsistent_live_runs`. An already-closed run only gets the
    acknowledgement (its pid evidence stays for ``reap_terminal_workers``, which
    ends the process); an open run row is reclaimed as well so
    ``current_run_id IS NULL <=> run terminal`` holds again.
    """
    row = conn.execute(
        "SELECT id, ended_at FROM task_runs WHERE task_id = ? AND id = ?", (task_id, int(run_id)),
    ).fetchone()
    if row is None:
        return False
    now = int(time.time())
    with _kb().write_txn(conn):
        still_open = row["ended_at"] is None
        if still_open:
            conn.execute(
                "UPDATE task_runs SET status = 'reclaimed', outcome = 'reclaimed', "
                "summary = COALESCE(summary, ?), ended_at = ?, claim_expires = NULL "
                "WHERE id = ? AND ended_at IS NULL",
                (f"operator cleared stranded run: {reason}", now, int(run_id)),
            )
            conn.execute(
                "UPDATE tasks SET current_run_id = NULL, claim_lock = NULL, claim_expires = NULL "
                "WHERE id = ? AND current_run_id = ?", (task_id, int(run_id)),
            )
        _kb()._append_event(conn, task_id, "stranded_run_cleared", {
            "run_id": int(run_id),
            "reason": reason,
            "reclaimed_open_run": still_open,
        }, run_id=int(run_id))
    return True
