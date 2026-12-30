"""Resumable worker-guardrail checkpoints for the Kanban dispatcher.

A worker guardrail stop (``worker_budget`` / ``worker_context_ceiling``) is a resumable
infrastructure checkpoint, not a failure: the card requeues to its source phase with its
claim released without charging ``consecutive_failures``, up to
``kanban.guardrail_max_continuations`` (default 3) continuations. A guardrail stop past
that bound parks the card ``blocked`` + ``gave_up`` (``guardrail_continuations_exhausted``,
sticky) for triage. Genuine crashes and non-guardrail timeouts never reach this module.

Split out of :mod:`hermes_cli.kanban_db_dispatch` (FILE_LINES ratchet); origin-resident
helpers are reached late-bound via ``_kb`` so monkeypatching ``kanban_db.<name>`` keeps
working. ``kanban_db_dispatch`` imports this module last, as ``_kg``.
"""

from __future__ import annotations

import sqlite3
from typing import Any
from typing import Optional

DEFAULT_GUARDRAIL_MAX_CONTINUATIONS = 3
GUARDRAIL_CONTINUATIONS_EXHAUSTED = "guardrail_continuations_exhausted"
_GUARDRAIL_STOP_SCAN_LIMIT = 50


def kanban_config() -> dict:
    """``config.yaml`` ``kanban:`` section, or ``{}`` when config can't be loaded."""
    try:
        from hermes_cli.config import load_config_readonly
        section = (load_config_readonly() or {}).get("kanban")
    except Exception:  # health: allow BLE001 -- an unreadable config must not stop a dispatch tick
        return {}
    return section if isinstance(section, dict) else {}


def resolve_guardrail_max_continuations(configured: Any = None) -> int:
    """``kanban.guardrail_max_continuations`` — guardrail continuations allowed before triage.

    A worker guardrail stop (``worker_budget`` / ``worker_context_ceiling``) is a resumable
    checkpoint: it requeues the card without charging ``consecutive_failures``. After this
    many continuations the next guardrail stop parks the card ``blocked`` + ``gave_up`` with
    reason ``guardrail_continuations_exhausted``. Default 3; ``0`` escalates the first stop.
    """
    if configured is None:
        configured = kanban_config().get("guardrail_max_continuations")
    if configured is None or isinstance(configured, bool):
        return DEFAULT_GUARDRAIL_MAX_CONTINUATIONS
    try:
        return max(0, int(configured))
    except (TypeError, ValueError):
        return DEFAULT_GUARDRAIL_MAX_CONTINUATIONS


def resumable_guardrail_reason(reason: Optional[str]) -> Optional[str]:
    """Normalize an explicit guardrail stop reason; anything else is ``None`` (genuine failure)."""
    from agent.worker_guardrails import RESUMABLE_GUARDRAIL_STOP_REASONS

    return reason if isinstance(reason, str) and reason in RESUMABLE_GUARDRAIL_STOP_REASONS else None


def _guardrail_continuation_count(conn: sqlite3.Connection, task_id: str) -> int:
    """Resumable guardrail checkpoints already on this card since its last completion/unblock.

    A deliberate operator ``unblocked`` event is a fresh start for the retry budget (it resets
    ``consecutive_failures`` too), so checkpoints closed before that event are not counted.
    Runs are ordered by their terminal event's row id against the latest ``unblocked`` event id
    — ``task_runs`` timestamps are second-granularity and cannot separate same-second runs.
    """
    from agent.worker_guardrails import classify_guardrail_stop

    epoch_event = conn.execute(
        "SELECT MAX(id) FROM task_events WHERE task_id = ? AND kind = 'unblocked'",
        (task_id,),
    ).fetchone()[0]
    rows = conn.execute(
        "SELECT r.outcome, r.metadata, "
        "  (SELECT MAX(e.id) FROM task_events e WHERE e.task_id = r.task_id AND e.run_id = r.id) "
        "    AS terminal_event_id "
        "FROM task_runs r WHERE r.task_id = ? AND r.ended_at IS NOT NULL "
        "ORDER BY r.id DESC LIMIT ?",
        (task_id, _GUARDRAIL_STOP_SCAN_LIMIT),
    ).fetchall()
    used = 0
    for row in rows:
        outcome = row["outcome"] or ""
        if outcome == "completed":
            break
        if epoch_event is not None and (row["terminal_event_id"] or 0) <= epoch_event:
            continue
        if outcome == "timed_out" and classify_guardrail_stop(outcome, row["metadata"]):
            used += 1
    return used


def book_guardrail_checkpoint(
    conn: sqlite3.Connection,
    task_id: str,
    row: sqlite3.Row,
    *,
    error: str,
    outcome: str,
    reason: str,
    retry_status: str,
    release_claim: bool,
    end_run: bool,
    guardrail_max_continuations: Optional[int] = None,
    event_payload_extra: Optional[dict] = None,
) -> bool:
    """Book a guardrail stop as a resumable checkpoint; never charges ``consecutive_failures``.

    Returns True only when the continuation bound is exhausted (card parked ``blocked`` +
    ``gave_up``, sticky for the operator); otherwise the card requeues to ``retry_status``
    with its claim released, workspace and deliverables untouched, and the resume state on
    the closed run row for the next attempt.
    """
    if guardrail_max_continuations is None:
        guardrail_max_continuations = resolve_guardrail_max_continuations()
    guardrail_max_continuations = max(0, int(guardrail_max_continuations or 0))
    failures = int(row["consecutive_failures"])
    prior = _guardrail_continuation_count(conn, task_id)
    continuation = prior + 1
    checkpoint = {
        "stop_reason": reason,
        "guardrail": reason,
        "guardrail_continuation": continuation,
        "guardrail_max_continuations": guardrail_max_continuations,
    }
    if prior < guardrail_max_continuations:
        if release_claim:
            conn.execute(
                "UPDATE tasks SET status = ?, claim_lock = NULL, claim_expires = NULL, "
                "worker_pid = NULL, worker_started_at = NULL, consecutive_failures = ?, "
                "last_failure_error = ? WHERE id = ? AND status = 'running'",
                (retry_status, failures, error, task_id),
            )
        else:
            conn.execute(
                "UPDATE tasks SET consecutive_failures = ?, last_failure_error = ? WHERE id = ?",
                (failures, error, task_id),
            )
        if end_run:
            detail: dict[str, Any] = {
                "failures": failures,
                "retry_status": retry_status,
                **checkpoint,
            }
            if event_payload_extra:
                detail.update(event_payload_extra)
            run_id = _kb._end_run(
                conn, task_id, outcome=outcome, status=outcome, error=error, metadata=detail,
            )
            _kb._append_event(conn, task_id, outcome, {"error": error, **detail}, run_id=run_id)
        return False

    exhausted_error = (
        f"[{GUARDRAIL_CONTINUATIONS_EXHAUSTED}] {error} "
        f"({guardrail_max_continuations} guardrail continuation(s) used)"
    )[:500]
    conn.execute(
        "UPDATE tasks SET status = 'blocked', "
        + ("claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
           if release_claim else "")
        + "consecutive_failures = ?, last_failure_error = ? "
        "WHERE id = ? AND status IN ('running', 'ready', 'review')",
        (failures, exhausted_error, task_id),
    )
    payload = {
        "failures": failures,
        "error": exhausted_error,
        "trigger_outcome": outcome,
        "retry_status": retry_status,
        "exhausted_reason": GUARDRAIL_CONTINUATIONS_EXHAUSTED,
        "guardrail_continuations_exhausted": True,
        "sticky": True,
        **checkpoint,
    }
    if event_payload_extra:
        payload.update(event_payload_extra)
    run_id = None
    if end_run:
        run_id = _kb._end_run(
            conn, task_id, outcome="gave_up", status="gave_up", error=exhausted_error,
            metadata=dict(payload),
        )
    _kb._append_event(conn, task_id, "gave_up", payload, run_id=run_id)
    return True


# Late-bound origin namespace (see module docstring; imported LAST to break the cycle).
from hermes_cli import kanban_db as _kb
