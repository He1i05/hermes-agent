"""Boot sweep for stale admissions nobody will resolve: the lost turns the unattended settlement
leaves paused (``gateway.session_unattended_unknown.settle_recovered_unattended``) and the queued
input stranded behind them.

Evidence of staleness is persisted, never guessed:

* the row's ``owner_epoch`` is an older runtime epoch — that owner process is gone (a row of the
  current epoch may be mid-settlement, and is never touched);
* no detached worker holds the execution (an unverified detached worker keeps its pause);
* the target session has been idle at least ``sessions.stale_admission_grace_days`` (a session
  row that is gone is a dangling target: it can only be resolved, never resumed).

Nothing is replayed. A stale lost turn settles through the same fenced ``resolve_unknown`` an
operator's ``/discard`` uses — terminal ``interrupted``, the notice committed to the transcript in
the same transaction — and the queued rows stranded behind it cancel through the fenced ``cancel``
(terminal ``cancelled``), so a week-old queued turn is not replayed when an old session is resumed.
Each row is its own short write (never one long transaction); a second run finds nothing to settle.
"""
from __future__ import annotations

import asyncio
import logging
import time

from persistence.core.errors import AuthorityRefusal, PersistenceError

logger = logging.getLogger(__name__)

#: ``sessions.stale_admission_grace_days`` default: a lost turn (or the queued input stranded behind
#: it) on a session idle at least this long is stale. 0 disables this grace sweep.
DEFAULT_GRACE_DAYS = 7

_DAY_S = 86400.0


def stale_admission_grace_days() -> float:
    """The profile's ``sessions.stale_admission_grace_days`` (in profile scope): 7 days by default,
    0 disables the sweep. A bad value or an unreadable config logs and falls back to the default —
    a corrupt config never blocks the boot sweep."""
    try:
        from hermes_cli.config import load_config
        sessions = load_config().get('sessions') or {}
        value = sessions.get('stale_admission_grace_days', DEFAULT_GRACE_DAYS)
    except Exception:  # health: allow BLE001 -- the sweep uses the default when config cannot be read
        logger.warning('sessions.stale_admission_grace_days could not be read; using %s days',
                       DEFAULT_GRACE_DAYS, exc_info=True)
        return float(DEFAULT_GRACE_DAYS)
    if isinstance(value, bool):
        value = DEFAULT_GRACE_DAYS
    try:
        return float(value)
    except (TypeError, ValueError):
        logger.warning('sessions.stale_admission_grace_days=%r is not a number; using %s days',
                       value, DEFAULT_GRACE_DAYS)
        return float(DEFAULT_GRACE_DAYS)


def _session_idle_seconds(store, session_id, now):
    """Seconds since *session_id* was last active (``last_activity_at``, else ``started_at``), or
    ``None`` when the row is gone (a dangling target, stale by definition)."""
    row = store.sessions.get(session_id)
    if row is None:
        return None
    last = getattr(row, 'last_activity_at', None) or getattr(row, 'started_at', None)
    if not last:
        return None
    return max(0.0, now - float(last))


def _held_executions(store, epoch, records) -> set[tuple[str, int | None, int | None]]:
    """``(target, owner_epoch, generation)`` of the unknown executions a detached worker hold keeps
    out of every settlement (the same holds ``settle_recovered_unattended`` honours)."""
    held = {hold['admission_id'] for hold in store.worker_executions.detached_holds(epoch=epoch)}
    return {(r.target_session_id, r.owner_epoch, r.generation) for r in records if r.admission_id in held}


def _is_stale(store, owner_epoch, session_id, *, epoch, grace, now) -> bool:
    """Whether a row of *owner_epoch* on *session_id* is stale: a dead owner boot and a session idle
    past the grace window."""
    if owner_epoch is None or owner_epoch == epoch:
        return False  # a row of this boot's epoch may be mid-settlement: never touch it
    idle = _session_idle_seconds(store, session_id, now)
    return idle is None or idle >= grace


def _stranded_queued(store, session_id, *, epoch, grace, now):
    """The target session's queued rows a stale lost turn strands: dead-epoch rows on a session idle
    past the grace window (a row admitted by THIS boot is never stranded, and stays)."""
    for row in store.admissions.list(session_id=session_id):
        if row.status == 'queued' and _is_stale(store, row.owner_epoch, session_id, epoch=epoch, grace=grace, now=now):
            yield row


def settle_stale_admissions(store, epoch: int, *, grace_days: float = DEFAULT_GRACE_DAYS, now: float | None = None) -> dict[str, int]:
    """Settle the stale ``unknown`` admissions boot recovery left paused and cancel the queued input
    stranded behind them. One fenced write per row, idempotent, never replays a turn.

    Returns counts by reason: ``unknown_settled`` (the lost turns resolved terminal ``interrupted``),
    ``queued_cancelled`` (stranded queued rows resolved terminal ``cancelled``), ``skipped_live``
    (current-epoch, detached-worker-held or inside the grace window) and ``skipped_refused`` (a
    concurrent owner won the row or the store refused the settlement).
    """
    from agent.turn_failure_copy import STALE_LOST_TURN_NOTICE
    from gateway.session_ingress_media import release_admission_media

    counts = {'unknown_settled': 0, 'queued_cancelled': 0, 'skipped_live': 0, 'skipped_refused': 0}
    if grace_days is None or grace_days <= 0:
        return counts
    grace = float(grace_days) * _DAY_S
    now = time.time() if now is None else float(now)
    records = store.admissions.list_unknown()
    held = _held_executions(store, epoch, records)
    for record in records:
        if (record.target_session_id, record.owner_epoch, record.generation) in held:
            counts['skipped_live'] += 1
            continue
        if not _is_stale(store, record.owner_epoch, record.target_session_id, epoch=epoch, grace=grace, now=now):
            counts['skipped_live'] += 1
            continue
        # Stranded queued rows first: the resolution below advances the FIFO the cancellation cannot.
        for queued in _stranded_queued(store, record.target_session_id, epoch=epoch, grace=grace, now=now):
            try:
                cancelled = store.admissions.cancel(epoch=epoch, admission_id=queued.admission_id)
            except (AuthorityRefusal, PersistenceError) as exc:
                counts['skipped_refused'] += 1
                logger.warning('Stale queued admission %s left queued: %s', queued.admission_id,
                               getattr(exc, 'reason', exc))
                continue
            if cancelled.status == 'terminal':
                counts['queued_cancelled'] += 1
                logger.info('Stale queued admission %s on session %s cancelled (stranded_behind_lost_turn)',
                            queued.admission_id, record.target_session_id)
            else:
                counts['skipped_live'] += 1
        try:
            store.admissions.resolve_unknown(epoch=epoch, admission_id=record.admission_id,
                                             generation=record.generation, notice=STALE_LOST_TURN_NOTICE)
        except (AuthorityRefusal, PersistenceError) as exc:
            counts['skipped_refused'] += 1
            logger.warning('Stale unknown admission %s left unknown: %s', record.admission_id,
                           getattr(exc, 'reason', exc))
            continue
        try:
            release_admission_media(store, record.admission_id)
        except Exception:  # health: allow BLE001 -- media release never undoes a committed resolution
            logger.warning('Stale admission %s resolved, but its media release failed', record.admission_id,
                           exc_info=True)
        counts['unknown_settled'] += 1
        logger.info('Lost turn %s on session %s settled interrupted after the idle grace window '
                    '(stale_lost_turn, not replayed)', record.admission_id, record.target_session_id)
    if counts['unknown_settled'] or counts['queued_cancelled']:
        logger.info('Stale admission sweep (%s): unknown_settled=%d queued_cancelled=%d '
                    'skipped_live=%d skipped_refused=%d grace_days=%s',
                    store.scope.hermes_home_key, counts['unknown_settled'], counts['queued_cancelled'],
                    counts['skipped_live'], counts['skipped_refused'], grace_days)
    return counts


async def sweep_stale_admissions_at_boot(store, epoch: int) -> None:
    """Boot-time wrapper around :func:`settle_stale_admissions` (off the owner loop, fail-open).

    Reads the profile's grace window and settles the stale lost turns plus the queued input
    stranded behind them. A sweep failure is logged with its traceback and never blocks the
    gateway boot.
    """
    try:
        await asyncio.to_thread(
            settle_stale_admissions, store, epoch,
            grace_days=await asyncio.to_thread(stale_admission_grace_days),
        )
    except Exception:
        logger.exception('Stale admission sweep failed at startup')
