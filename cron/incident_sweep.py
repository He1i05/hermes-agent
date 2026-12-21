"""Sweeper for cron failure incidents that were recorded but never announced.

The scheduler announces a failure from inside the failing run (``cron.scheduler``) and stamps
``alerted_at`` only once the send reports success. That leaves a real hole: a job whose failure
lane is ``local`` (or whose send errored / was suppressed) records an incident nobody ever hears
about, and the next successful run resolves it — a silent failure. This module is the backstop.

Every incident older than ``SWEEP_MIN_AGE_MINUTES`` with ``alerted_at IS NULL`` and
``silenced_at IS NULL`` is announced once per job, through ``cron.incident_alert_delivery`` when
that config key is set (else the job's own non-local failure lane — the channel the operator
already associates with that job). ``alerted_at`` is stamped ONLY after the send reports success,
so a failed delivery stays pending for the next pass; a row with no usable lane stays pending too
and ``hermes cron doctor`` reports it (never a silent NULL).

Age threshold: 15 minutes. The in-run path stamps within seconds of the failure, and the
restart-safe queue's drain runs on the gateway's 60s housekeeping tick, so anything older than
15 minutes has genuinely been abandoned by the primary path; sweeping sooner would race it and
double-announce. Retries of a failed sweep are gated to the same 15-minute cadence for the same
reason (no per-minute hammering of a down channel).
"""

from __future__ import annotations

import contextlib
import logging
import re
import time
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

SWEEP_MIN_AGE_MINUTES = 15.0
SWEEP_RETRY_SECONDS = 15 * 60.0
# A manual sweep rides the operator's own command: wait for a concurrent gateway sweep to finish
# rather than telling them "try again" for something the other process is already sending.
FORCED_LOCK_WAIT_SECONDS = 20.0
SWEEP_LOCK_NAME = ".incident-sweep.lock"
SWEEP_LOCKED_REASON = (
    "another incident sweep is already running for this profile home"
)
CONFIG_KEY = "incident_alert_delivery"
# Lanes a synthetic sweep job cannot use: ``local`` sends nowhere and ``origin`` needs the failing
# run's captured source, which a sweep does not have. Treating either as a lane would let
# ``_deliver_result`` return "success" without a message leaving the process.
_UNUSABLE_LANES = frozenset({"", "local", "origin"})
NO_LANE_REASON = (
    "no alert lane resolved — set cron.incident_alert_delivery, or give the job a non-local "
    "failure_deliver/deliver"
)
_LAST_ATTEMPT: dict[str, float] = {}

Deliver = Callable[..., Optional[str]]


def _normalized(value: Any) -> str:
    """Normalize a deliver value for comparison (lists joined, ``local``/``origin`` mapped to "")."""
    if isinstance(value, (list, tuple)):
        value = ",".join(str(item).strip() for item in value if str(item or "").strip())
    lane = str(value or "").strip()
    if not lane:
        return ""
    try:
        from cron.scheduler_delivery import _normalize_deliver_value

        lane = str(_normalize_deliver_value(lane) or "").strip()
    except (ImportError, TypeError, ValueError, AttributeError):  # a normalization bug must not hide the operator's lane
        pass
    return "" if lane.lower() in _UNUSABLE_LANES else lane


def configured_lane() -> str:
    """``cron.incident_alert_delivery`` — the operator's alert lane for unannounced incidents."""
    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
        cron_cfg = cfg.get("cron") if isinstance(cfg, dict) else None
        value = cron_cfg.get(CONFIG_KEY) if isinstance(cron_cfg, dict) else None
    except Exception:  # health: allow BLE001 -- a malformed or unreadable config must fall back to no configured lane, never abort a sweep
        return ""
    return _normalized(value)


def job_alert_lane(job: Optional[dict[str, Any]]) -> str:
    """The lane a job's own failure notices use (``failure_deliver`` then ``deliver``)."""
    job = job or {}
    for key in ("failure_deliver", "deliver"):
        lane = _normalized(job.get(key))
        if lane:
            return lane
    return ""


def resolve_lane(job: Optional[dict[str, Any]], override: str = "") -> str:
    """Alert lane for one job: explicit override, then config, then the job's own lane."""
    return _normalized(override) or configured_lane() or job_alert_lane(job)


def _ledger_missing() -> bool:
    """A served profile that never ran cron has no ledger file; do not create one to sweep it.

    Same rule as ``drain_delivery_queue``, which skips the sqlite open/create until a worker has
    actually queued something: the housekeeping tick must not mint ``cron/executions.db`` in a
    profile that has never run a job.
    """
    try:
        from cron import incidents

        return not incidents._db_path().exists()
    except (ImportError, OSError):
        return False


def _short_error(text: Any, limit: int = 200) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    return cleaned[:limit] if len(cleaned) > limit else cleaned


def compose_notice(job: Optional[dict[str, Any]], rows: Iterable[dict[str, Any]]) -> str:
    """One batched alert for every unannounced incident of one job."""
    job = job or {}
    label = job.get("name") or job.get("job_id") or "unknown job"
    rows = list(rows)
    lines = [
        f"⚠️ {len(rows)} cron incident(s) were recorded but never announced — {label}",
        "",
    ]
    for row in rows:
        lines.append(
            f"- {row.get('id')}  state={row.get('state')}  "
            f"first seen {row.get('first_seen_at')}"
        )
        lines.append(f"  {_short_error(row.get('error')) or '(no error text)'}")
    lines.extend([
        "",
        "This is the unattended-incident sweeper closing a gap: the failing run recorded the "
        "incident but its alert never left the process. `hermes cron incidents ack <id>` silences "
        "a signature for good.",
    ])
    return "\n".join(lines)


def _load_job(job_id: str) -> dict[str, Any]:
    """Best-effort job record (a removed job still alerts, on the config lane)."""
    try:
        from cron.jobs import get_job

        return get_job(job_id) or {}
    except Exception as exc:
        logger.debug("Incident sweep: job %s unavailable: %s", job_id, exc, exc_info=True)
        return {}


def _deliver_via_scheduler(
    lane: str, text: str, *, job: Optional[dict[str, Any]], adapters=None, loop=None
) -> Optional[str]:
    """Send through the real cron delivery seam; ``None`` on success, else an error string."""
    from cron import scheduler_delivery

    job = job or {}
    synthetic = {
        "id": str(job.get("id") or "cron-incident-sweep"),
        "name": f"Cron incident sweep ({job.get('name') or job.get('id') or 'unknown job'})",
        "deliver": lane,
        "failure_deliver": lane,
    }
    try:
        error = scheduler_delivery._deliver_result(
            synthetic, text, adapters=adapters, loop=loop, for_failure=True
        )
    except Exception as exc:  # a delivery exception is a failed attempt, not a sweep crash
        logger.warning("Incident sweep delivery raised: %s", exc, exc_info=True)
        return str(exc)
    if not error and synthetic.get("_notification_all_targets_suppressed"):
        # Every target hid the notice (the destination profile mutes warning notifications). That
        # is a durable disposition, not an announcement — the in-run path refuses to stamp it and
        # so must the sweep, or the row would look announced while nobody read it.
        return "notification suppressed by every target"
    return error


def _empty_report() -> dict[str, Any]:
    """The report shape every caller sees, including the no-ledger and locked short-circuits."""
    return {"pending": 0, "alerted": [], "failed": [], "undeliverable": [], "errors": {}}


def sweep_unannounced(
    *,
    deliver: Deliver,
    min_age_minutes: float = SWEEP_MIN_AGE_MINUTES,
    now: Optional[datetime] = None,
    job_lookup: Optional[Callable[[str], dict[str, Any]]] = None,
    lane_override: str = "",
) -> dict[str, Any]:
    """Announce every never-announced incident older than *min_age_minutes*, exactly once.

    *deliver* is ``deliver(lane, text, job=<job dict>) -> None | error string``. A row is stamped
    only when its job's send succeeded, so a partial failure re-tries just the failed job's rows.
    """
    from cron import incidents

    lookup = job_lookup or _load_job
    report: dict[str, Any] = _empty_report()
    if _ledger_missing():
        return report
    # Acked rows from before the silencing columns existed carry a NULL alert with no reason; the
    # ack IS the disposition, so record it instead of paging the operator about it.
    normalized = incidents.silence_unannounced_acked()
    if normalized:
        report["normalized_acked"] = normalized

    rows = incidents.pending_unannounced(min_age_minutes, now=now)
    report["pending"] = len(rows)
    if not rows:
        return report

    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for row in rows:
        groups.setdefault(str(row.get("job_id") or ""), []).append(row)

    for job_id, group in groups.items():
        job = lookup(job_id) or {}
        job = dict(job, job_id=job.get("id") or job_id)
        lane = resolve_lane(job, lane_override)
        ids = [row["id"] for row in group]
        if not lane:
            report["undeliverable"].extend(ids)
            report["undeliverable_reason"] = NO_LANE_REASON
            continue
        error = deliver(lane, compose_notice(job, group), job=job)
        if error:
            report["failed"].extend(ids)
            report["errors"][job_id] = _short_error(error, 300)
            continue
        incidents.stamp_alerted(ids, now=now)
        report["alerted"].extend(ids)
    return report


def _home_key() -> str:
    """Profile-home key for the retry cadence. One gateway process ticks every profile, so a
    process-global stamp would let the first profile of each window starve all the others."""
    try:
        from hermes_constants import get_hermes_home, hermes_home_key

        return hermes_home_key(get_hermes_home())
    except (ImportError, OSError, RuntimeError, TypeError):
        return ""


def _lock_path() -> Path:
    """Sibling of the ledger, so two processes sweeping one profile home share one lock."""
    from cron import incidents

    return incidents._db_path().parent / SWEEP_LOCK_NAME


@contextmanager
def sweep_lock(wait_seconds: float = 0.0):
    """Exclusive advisory lock for one home's sweep; yields whether it was acquired.

    The send happens outside the transaction that stamps ``alerted_at``, so two sweeps of the same
    ledger could both read the same pending row and both announce it. One gateway per host plus the
    per-home cadence make that rare, not impossible (a manual `hermes cron incidents sweep` beside
    the tick). Windows has no ``fcntl``; there the cadence is the only guard.
    """
    try:
        import fcntl
    except ImportError:  # Windows: no advisory lock to take
        yield True
        return
    path = _lock_path()
    if not path.parent.is_dir():  # never mint a cron dir for a profile that has none
        yield True
        return
    handle = open(path, "a+", encoding="utf-8")
    deadline = time.monotonic() + max(0.0, wait_seconds)
    try:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    yield False
                    return
                time.sleep(0.25)
        try:
            yield True
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def run(
    *,
    adapters=None,
    loop=None,
    deliver: Optional[Deliver] = None,
    min_age_minutes: float = SWEEP_MIN_AGE_MINUTES,
    now: Optional[datetime] = None,
    force: bool = False,
    lane_override: str = "",
    job_lookup: Optional[Callable[[str], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Gateway/CLI entry point. Never raises; a broken sweep must not break the caller's tick.

    ``force=True`` (the CLI) skips the retry cadence gate; the housekeeping tick leaves it False so
    a down channel is retried once per ``SWEEP_RETRY_SECONDS``, not once per tick. The cadence is
    per profile home: one gateway ticks every profile and each profile's ledger sweeps on its own.
    """
    started = time.monotonic()
    key = _home_key()
    if not force:
        last = _LAST_ATTEMPT.get(key)
        if last is not None and started - last < SWEEP_RETRY_SECONDS:
            return {"skipped": "interval"}
    _LAST_ATTEMPT[key] = started
    if _ledger_missing():
        return _empty_report()

    def _default_deliver(lane: str, text: str, *, job=None) -> Optional[str]:
        return _deliver_via_scheduler(
            lane, text, job=job, adapters=adapters, loop=loop
        )

    with sweep_lock(FORCED_LOCK_WAIT_SECONDS if force else 0.0) as acquired:
        if not acquired:
            # Another process owns this home's sweep: it will announce the same rows. Never report
            # an announcement we did not make.
            return {"skipped": "locked", "reason": SWEEP_LOCKED_REASON}
        try:
            return sweep_unannounced(
                deliver=deliver or _default_deliver,
                min_age_minutes=min_age_minutes,
                now=now,
                lane_override=lane_override,
                job_lookup=job_lookup,
            )
        except Exception as exc:
            logger.warning("Incident sweep failed: %s", exc, exc_info=True)
            return {"error": str(exc)}
