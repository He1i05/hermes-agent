"""Gateway stop-path step for kanban: bounded drain, then requeue instead of crash.

The stop path already interrupts every in-flight turn (``agent.restart_drain_timeout``
defaults to 0) and the dispatcher's post-restart sweep then books a still-``running`` card
``crashed`` / ``owner admission interrupted`` - retry budget charged, a false failure on the
card, a respawn-guard cooldown for a loss the card never caused (12 of 23 crash records in
the 2026-12-29 48h audit, clustered on four gateway restarts).

Between the turn drain and the interrupt phase the gateway therefore spends one bounded
step on kanban: close admission, let in-flight workers finish inside
``kanban.shutdown_drain_grace_seconds`` (default 30s, clamped to the stop watchdog leash so
shutdown stays bounded), and write whatever is still ``running`` back as
``requeued_on_restart``. The mechanics live in :mod:`hermes_cli.kanban_restart_drain`; this
module only sizes the window against the live stop envelope.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def kanban_stop_budget(runner: object, *, timeout: float, elapsed: float) -> float:
    """Seconds this stop may still wait for in-flight kanban workers.

    ``kanban.shutdown_drain_grace_seconds`` capped by what the watchdog leash has left after
    ``elapsed`` (the same ceiling arithmetic as the cron drain budget, but with no drain-timeout
    floor: the kanban wait is a new phase after the turn drain already spent its window, so the
    supervisor's stop deadline is never outrun by a later phase).
    """
    from gateway.restart import effective_stop_watchdog_delay
    from gateway.shutdown_watchdog import resolve_shutdown_watchdog_delay
    from hermes_cli.kanban_restart_drain import resolve_kanban_drain_budget, shutdown_drain_grace_seconds

    grace = shutdown_drain_grace_seconds()
    leash = effective_stop_watchdog_delay(runner, resolve_shutdown_watchdog_delay(timeout))
    return resolve_kanban_drain_budget(grace, watchdog_delay=leash, elapsed=elapsed)


async def drain_kanban_on_shutdown(runner: object, *, timeout: float, elapsed: float) -> list[str]:
    """Let in-flight kanban workers finish inside the grace window, then requeue survivors.

    Returns the requeued task ids. Never raises: a kanban-drain failure must not abort an
    otherwise healthy shutdown (the pre-existing crash sweep is still the backstop).
    """
    try:
        from hermes_cli import kanban_restart_drain as krd

        budget = kanban_stop_budget(runner, timeout=timeout, elapsed=elapsed)
        requeued = await krd.drain_kanban_workers_for_shutdown(grace_seconds=max(budget, 0.0))
        if requeued:
            logger.info(
                "Shutdown kanban drain: requeued %d in-flight card(s) as %s after %.0fs grace "
                "(no failure charged): %s",
                len(requeued), krd.SHUTDOWN_REQUEUE_OUTCOME, budget, ", ".join(requeued),
            )
        return requeued
    except Exception:
        logger.warning("Shutdown kanban drain failed; in-flight cards fall back to the crash sweep",
                       exc_info=True)
        return []
