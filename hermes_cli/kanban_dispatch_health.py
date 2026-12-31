"""Dispatcher health: normal slot saturation is not a stuck dispatcher.

The gateway watcher (``gateway/kanban_watchers.py``) and the standalone daemon
(``hermes_cli/kanban_ops.py``) used to warn ``dispatcher stuck ... Check
profile health`` whenever ready work stayed queued for six ticks with zero
spawns. Normal per-profile capacity saturation (e.g. ``builder`` 2/2 while
``scout`` has no ready work) produced the same alarm and sent operators looking
for a broken profile/PATH/credential instead of a full slot.

Ticks are classified from the board's own result:

* ``paused`` — ``kanban.max_spawn <= 0``: an intentional operator pause, not
  backpressure. Classified before capacity so a config pause never sends the
  operator to a cap knob that cannot unpause it.
* ``capacity`` — a configured cap, memory pressure, or another dispatcher's
  lock held ready work back; this is backpressure, never profile illness.
* ``held`` — the respawn guard or rate-limit cooldown deferred the card.
* ``ok`` — the tick spawned work or made state progress.
* ``stuck`` — ready work remains and the dispatcher did nothing and holds no
  known reason; only this emits ``dispatcher stuck``.

Overflow policy is deliberately cap-only between *profiles*: no card is rerouted to
another profile (``scout`` is read-only and a builder code card must never run there).
``kanban.max_in_progress_per_profile_overrides`` is the reversible per-profile cap
adjustment. A device spill (``kanban.acer_overflow``) is separate and opt-in; the capacity
warning reports its LIVE state from the tick's ``OverflowTickSummary`` (availability and
reason, eligible/ineligible candidates, routed running/limit and headroom) instead of
asserting a hardcoded "no overflow target".
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from hermes_cli.kanban_acer_overflow import OverflowTickSummary

HEALTH_WINDOW = 6
WARN_THROTTLE_SECONDS = 300

_PROGRESS_FIELDS = (
    "reclaimed",
    "promoted",
    "reconciled_orphans",
    "reaped_terminal_workers",
    "auto_assigned_default",
    "crashed",
    "auto_blocked",
    "timed_out",
    "stale",
    "deploy_tree_refused",
    "worktree_checked_out",
    "rate_limited",
    "work_present",
    "infrastructure_crashed",
)


def validate_per_profile_overrides(raw: Any) -> dict[str, int]:
    """Validate ``kanban.max_in_progress_per_profile_overrides``.

    ``None`` means no overrides. Any malformed mapping is refused wholesale so
    a half-edited config never silently lifts or halves a cap.
    """
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("must be a mapping of profile name -> positive integer cap")
    overrides: dict[str, int] = {}
    for profile, value in raw.items():
        if not isinstance(profile, str) or not profile.strip():
            raise ValueError(f"profile name {profile!r} is not a non-empty string")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"cap for {profile!r} is {value!r}, not an integer >= 1")
        overrides[profile.strip()] = value
    return overrides


def parse_per_profile_overrides_config(
    raw: Any, *, logger: Optional[Any] = None
) -> dict[str, int]:
    """Best-effort override map for config paths that warn and continue."""
    try:
        return validate_per_profile_overrides(raw)
    except ValueError as exc:
        if logger is not None:
            logger.warning(
                "kanban dispatcher: invalid kanban.max_in_progress_per_profile_overrides (%s); ignoring it",
                exc,
            )
        return {}


def base_per_profile_cap(raw: Any) -> Optional[int]:
    """Normalize the board-wide ``max_in_progress_per_profile`` value."""
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        return None
    return raw


def effective_per_profile_cap(
    base: Optional[int], overrides: Optional[Mapping[str, int]], assignee: Optional[str]
) -> Optional[int]:
    """Cap for ``assignee``: its override wins, else the board-wide base cap."""
    if assignee and overrides:
        override = overrides.get(assignee)
        if isinstance(override, int) and not isinstance(override, bool) and override > 0:
            return override
    return base if base is not None and base > 0 else None


def describe_suppression(results: Iterable[Optional[Any]]) -> str:
    """One line naming why the tick(s) held ready work back, or ``""``.

    ``active_pr=1, recent_success=2, rate_limited=1, per_profile_capped=3,
    acer_overflow_deferred=1, skipped_locked=1, memory_pressure=critical`` —
    the respawn-guard reasons counted per task plus the tick-level holds. Feeds
    the backpressure/stuck warnings of the CLI daemon and the embedded gateway
    dispatcher.
    """
    counts: dict[str, int] = {}
    pressure: Optional[str] = None
    for res in results:
        if res is None:
            continue
        for _task_id, reason in getattr(res, "respawn_guarded", ()) or ():
            counts[reason] = counts.get(reason, 0) + 1
        deploy_refused = getattr(res, "deploy_tree_refused", ()) or ()
        if deploy_refused:
            counts["deploy_tree_refused"] = counts.get("deploy_tree_refused", 0) + len(deploy_refused)
        checked_out = getattr(res, "worktree_checked_out", ()) or ()
        if checked_out:
            counts["worktree_checked_out"] = counts.get("worktree_checked_out", 0) + len(checked_out)
        capped = getattr(res, "skipped_per_profile_capped", ()) or ()
        if capped:
            counts["per_profile_capped"] = counts.get("per_profile_capped", 0) + len(capped)
        overflow_deferred = getattr(res, "acer_overflow_deferred", ()) or ()
        if overflow_deferred:
            counts["acer_overflow_deferred"] = (
                counts.get("acer_overflow_deferred", 0) + len(overflow_deferred)
            )
        rate_limited = getattr(res, "rate_limited", ()) or ()
        if rate_limited:
            counts["rate_limited"] = counts.get("rate_limited", 0) + len(rate_limited)
        if getattr(res, "skipped_locked", False):
            counts["skipped_locked"] = counts.get("skipped_locked", 0) + 1
        pressure = getattr(res, "memory_pressure", None) or pressure
    parts = [f"{k}={v}" for k, v in sorted(counts.items())]
    if pressure:
        parts.append(f"memory_pressure={pressure}")
    return ", ".join(parts)


@dataclass(frozen=True)
class ProfileSaturation:
    """One profile at its per-profile cap with ready cards queued behind it."""

    profile: str
    active: int
    limit: int
    queued: int


@dataclass(frozen=True)
class TickHealth:
    """Classification of one dispatcher tick."""

    kind: str  # ok | paused | capacity | held | stuck
    progress: bool = False
    spawned: int = 0
    saturation: tuple[ProfileSaturation, ...] = ()
    capacity_block: Optional[str] = None
    paused: Optional[str] = None
    memory_pressure: Optional[str] = None
    locked: bool = False
    held_back: str = ""
    queued: int = 0
    ready_queued: int = 0
    overflow: Optional[OverflowTickSummary] = None


def _collect_profile_saturation(results: list[Any]) -> tuple[ProfileSaturation, ...]:
    queued: dict[str, set[str]] = {}
    active: dict[str, int] = {}
    limits: dict[str, int] = {}
    for res in results:
        limit_map = getattr(res, "skipped_per_profile_limits", None) or {}
        for task_id, assignee, current in getattr(res, "skipped_per_profile_capped", ()) or ():
            queued.setdefault(assignee, set()).add(task_id)
            active[assignee] = max(active.get(assignee, 0), int(current))
            limit = limit_map.get(assignee)
            if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
                limits[assignee] = limit
    saturation = [
        ProfileSaturation(
            profile=profile,
            active=active.get(profile, 0),
            limit=limits[profile],
            queued=len(task_ids),
        )
        for profile, task_ids in sorted(queued.items())
        if profile in limits and active.get(profile, 0) >= limits[profile]
    ]
    return tuple(saturation)


def assess_tick(results: Iterable[Optional[Any]], *, ready_pending: bool) -> TickHealth:
    """Classify one dispatcher tick from its per-board results."""
    items = [res for res in results if res is not None]
    spawned = sum(len(getattr(res, "spawned", ()) or ()) for res in items)
    progress = spawned > 0 or any(
        bool(getattr(res, name, None)) for res in items for name in _PROGRESS_FIELDS
    )
    saturation = _collect_profile_saturation(items)
    queued = sum(entry.queued for entry in saturation)
    capacity_block = next(
        (getattr(res, "capacity_blocked", None) for res in items if getattr(res, "capacity_blocked", None)),
        None,
    )
    paused = next(
        (getattr(res, "spawning_paused", None) for res in items if getattr(res, "spawning_paused", None)),
        None,
    )
    pressure = next(
        (getattr(res, "memory_pressure", None) for res in items if getattr(res, "memory_pressure", None)),
        None,
    )
    locked = any(bool(getattr(res, "skipped_locked", False)) for res in items)
    held_back = describe_suppression(items)
    ready_queued = sum(int(getattr(res, "ready_queued", 0) or 0) for res in items)
    overflow = next(
        (
            summary
            for res in items
            if (summary := getattr(res, "overflow", None)) is not None
        ),
        None,
    )
    if not ready_pending or spawned:
        kind = "ok"
    elif paused:
        # Config pause wins over saturation/pressure/lock: the cause is the
        # operator's max_spawn=0, not backpressure.
        kind = "paused"
    elif saturation or capacity_block or pressure or locked:
        kind = "capacity"
    elif progress:
        kind = "ok"
    elif held_back:
        kind = "held"
    else:
        kind = "stuck"
    return TickHealth(
        kind=kind,
        progress=progress,
        spawned=spawned,
        saturation=saturation,
        capacity_block=capacity_block,
        paused=paused,
        memory_pressure=pressure,
        locked=locked,
        held_back=held_back,
        queued=queued or ready_queued,
        ready_queued=ready_queued,
        overflow=overflow,
    )


def _format_profile(entry: ProfileSaturation) -> str:
    return f"{entry.profile} {entry.active}/{entry.limit} active ({entry.queued} queued)"


def format_overflow_state(overflow: Optional[OverflowTickSummary]) -> str:
    """One deterministic line of LIVE overflow state for the capacity warning.

    Sourced from the tick's ``OverflowTickSummary`` (the planner + availability check that
    actually ran): availability and its reason, eligible/ineligible candidate counts,
    routed running/limit and headroom. Never a hardcoded "no overflow target" claim; when
    the planner could not run the line says so.
    """
    if overflow is None:
        return (
            "overflow: not-evaluated (custom spawn or dry-run tick; no kanban.acer_overflow "
            "planner ran; no card is rerouted to another profile)"
        )
    if not overflow.enabled:
        return (
            "overflow: enabled=false reason=" + (overflow.reason or "disabled")
            + " routed=0/0 eligible_ready=0 headroom=0 tick_routed=0 (kanban.acer_overflow "
            "is off; no card is rerouted to another profile)"
        )
    return (
        "overflow: enabled=true "
        f"available={'true' if overflow.available else 'false'} "
        f"reason={overflow.reason or 'unknown'} "
        f"routed={overflow.routed_running}/{overflow.routed_limit} "
        f"eligible_ready={overflow.eligible_ready} "
        f"ineligible_ready={overflow.ineligible_ready} "
        f"headroom={overflow.routed_headroom} "
        f"overflow_room={overflow.overflow_room} "
        f"tick_routed={overflow.routed_this_tick} "
        "deferred="
        + (
            ",".join(f"{reason[:80]}={count}" for reason, count in overflow.deferred_reasons)
            or "none"
        )
    )


def format_capacity_warning(health: TickHealth, ticks: int) -> str:
    """Distinct capacity/backpressure warning naming saturated profiles and counts."""
    details = [_format_profile(entry) for entry in health.saturation]
    if health.capacity_block:
        details.append(health.capacity_block)
    if health.memory_pressure:
        details.append(f"memory_pressure={health.memory_pressure}")
    if health.locked:
        details.append("board lock held by another dispatcher")
    detail = "; ".join(details) or "ready work held by configured capacity"
    if (health.capacity_block or "").startswith("max_spawn "):
        advice = "Raise kanban.max_spawn for a higher board-wide concurrency cap."
    else:
        advice = (
            "Raise kanban.max_in_progress_per_profile or set "
            "kanban.max_in_progress_per_profile_overrides.<profile> for more capacity."
        )
    return (
        f"kanban dispatcher capacity saturated (backpressure): ready work held for "
        f"{ticks} consecutive ticks with 0 spawns — {detail}; queued={health.queued} "
        f"ready card(s). {format_overflow_state(health.overflow)}; normal saturation, "
        f"not a profile-health failure. {advice}"
    )


def format_paused_warning(health: TickHealth, ticks: int) -> str:
    """Operator pause (``kanban.max_spawn=0``): a config choice, not backpressure."""
    paused = health.paused or "max_spawn=0"
    return (
        f"kanban dispatcher PAUSED: spawning is intentionally disabled "
        f"(kanban.{paused} in config) — ready work held for {ticks} consecutive ticks "
        f"with 0 spawns; queued={health.queued} ready card(s). This is an operator pause, "
        f"not backpressure and not a profile-health failure. Resume with "
        f"`hermes config set kanban.max_spawn <N>` or "
        f"`hermes config unset kanban.max_spawn`."
    )


def format_held_warning(health: TickHealth, ticks: int) -> str:
    """Backpressure from an intentional guard/cooldown (not capacity or illness)."""
    return (
        f"kanban dispatcher backpressure: ready work held for {ticks} consecutive ticks "
        f"with 0 spawns — {health.held_back or 'respawn guard'}. Not a profile-health failure."
    )


def format_stuck_warning(health: TickHealth, ticks: int) -> str:
    """Only emitted when ready work has no spawn, no progress and no known hold."""
    held = f" Last tick held back: {health.held_back}." if health.held_back else ""
    return (
        f"kanban dispatcher stuck: ready queue non-empty for {ticks} consecutive ticks "
        f"with 0 workers spawned and no dispatcher progress.{held} Check profile health "
        f"(venv, PATH, credentials) and `hermes kanban list --status ready`."
    )


@dataclass
class DispatcherHealthTracker:
    """Consecutive-tick streaks and throttled warning text for one dispatcher loop."""

    window: int = HEALTH_WINDOW
    throttle_seconds: int = WARN_THROTTLE_SECONDS
    _streaks: dict[str, int] = field(
        default_factory=lambda: {"stuck": 0, "backpressure": 0, "paused": 0}
    )
    _last_warn_at: dict[str, int] = field(
        default_factory=lambda: {"stuck": 0, "backpressure": 0, "paused": 0}
    )

    def reset(self) -> None:
        for key in self._streaks:
            self._streaks[key] = 0

    def observe(self, health: TickHealth, *, now: int) -> Optional[str]:
        """Update streaks for *health*; return a warning line only when due."""
        kind = health.kind
        if kind == "ok":
            self.reset()
            return None
        # ``paused`` has its own streak/throttle bucket so an operator pause is
        # never suppressed behind a capacity warning (and vice versa).
        bucket = kind if kind in ("stuck", "paused") else "backpressure"
        for other in self._streaks:
            if other != bucket:
                self._streaks[other] = 0
        self._streaks[bucket] += 1
        last = self._last_warn_at[bucket]
        if self._streaks[bucket] < self.window or (last and now - last < self.throttle_seconds):
            return None
        self._last_warn_at[bucket] = now
        if kind == "capacity":
            return format_capacity_warning(health, self._streaks[bucket])
        if kind == "held":
            return format_held_warning(health, self._streaks[bucket])
        if kind == "paused":
            return format_paused_warning(health, self._streaks[bucket])
        return format_stuck_warning(health, self._streaks[bucket])


def positive_int(value: Any, default: int, *, minimum: int = 1) -> int:
    """Parse an int config value, falling back to *default* when malformed or below *minimum*."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= minimum else default
