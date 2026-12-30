"""Overflow-aware spawn budget and per-tick live overflow summary for the dispatcher.

Split out of ``hermes_cli.kanban_db_dispatch``; origin-resident helpers are reached late-bound
via ``_kbd`` (and ``kanban_db`` helpers via ``_kb``) so monkeypatching
``kanban_db_dispatch.<name>`` / ``kanban_db.<name>`` keeps working. ``kanban_db_dispatch``
re-imports the names at the bottom of the module.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from hermes_cli.kanban_acer_overflow import AcerOverflowTick, OverflowTickSummary
    from hermes_cli.kanban_db_dispatch import DispatchResult


def _tick_spawn_budget(
    conn: sqlite3.Connection,
    result: DispatchResult,
    *,
    max_spawn: Optional[int],
    max_in_progress: Optional[int],
    board: Optional[str],
    overflow: Optional[AcerOverflowTick] = None,
) -> tuple[bool, Optional[int]]:
    """``(may_spawn, spawn_budget)`` for this tick; ``budget None`` = uncapped.

    ``max_spawn`` is a live per-board concurrency cap (running + this tick's
    spawns), not a per-tick budget — a per-tick reading would grow concurrency
    by N every tick. ``max_in_progress`` is a HOST-level cap: running workers on
    every other board count against the same budget, else N boards multiply the
    cap by N — exactly the fan-out the memory-derived default exists to prevent.
    """
    # The gateway stop closed admission (hermes_cli.kanban_restart_drain): a tick already
    # running in a thread must not claim/spawn a worker the stop is about to kill. Reclaim
    # work in this tick already happened above; only new spawns are refused.
    from hermes_cli.kanban_restart_drain import shutdown_drain_active
    if shutdown_drain_active():
        result.spawning_paused = "gateway_shutdown_drain"
        return False, None

    # Count already-running tasks so max_spawn enforces concurrency, not a per-tick
    # budget: "running" tasks stay until a terminal board call or TTL reclaims them.
    running_count = 0
    spawn_budget: Optional[int] = None
    if max_spawn is not None or max_in_progress is not None:
        running_count = _kbd.count_running_tasks(conn)

    # Both ready and review loops consume from the same budget.
    if max_spawn is not None:
        if max_spawn <= 0:  # 0 pauses (operator pause); <0 is a config typo
            result.spawning_paused = f"max_spawn={max_spawn}"
            return False, None
        if running_count >= max_spawn:
            result.capacity_blocked = f"max_spawn {running_count}/{max_spawn}"
            return False, None
        spawn_budget = max_spawn - running_count

    total_running: Optional[int] = None
    base_capped = False
    if max_in_progress is not None:
        total_running = running_count + _kbd.count_running_tasks_other_boards(board)
        if total_running >= max_in_progress:
            if overflow is None:
                result.capacity_blocked = f"max_in_progress {total_running}/{max_in_progress}"
                return False, None
            base_capped = True
            spawn_budget = 0
        else:
            remaining = max_in_progress - total_running
            if spawn_budget is None or spawn_budget > remaining:
                spawn_budget = remaining

    # Memory-pressure guard: a static cap can't see the host's actual state.
    # critical -> spawn nothing this tick; elevated -> at most one new worker.
    # Reclaim/promotion already ran, so bookkeeping stays live; deferred tasks
    # wait for a later tick. "unknown" imposes no restriction.
    pressure = _kbd._memory_pressure_level()
    if pressure == "critical":
        result.memory_pressure = pressure
        _kb._log.warning(
            "kanban dispatch: system memory pressure is critical; "
            "spawning no new workers this tick (deferred, not dropped)"
        )
        return False, None
    if pressure == "elevated":
        result.memory_pressure = pressure
        if spawn_budget is None or spawn_budget > 1:
            _kb._log.warning(
                "kanban dispatch: system memory pressure is elevated; "
                "limiting to at most 1 new worker this tick"
            )
            spawn_budget = 1

    if overflow is not None:
        # Dynamic Acer overflow plan. Disabled/guard-failed/unguarded plans are all
        # zeros (no probe, no extra slot); base caps above stay exactly as shipped.
        may_spawn, budget = _kbd.apply_tick_budget(
            conn, overflow, max_in_progress=max_in_progress, base_capped=base_capped,
            running_count=running_count, total_running=total_running, pressure=pressure,
            sample_fn=_kbd._system_memory_sample, spawn_budget=spawn_budget, max_spawn=max_spawn,
        )
        if not may_spawn and base_capped:
            result.capacity_blocked = f"max_in_progress {total_running}/{max_in_progress}"
        return may_spawn, budget
    return True, spawn_budget


def _overflow_summary(
    conn: sqlite3.Connection, overflow: Optional[AcerOverflowTick], rows: list[Any],
    result: DispatchResult, *, board: Optional[str],
) -> Optional[OverflowTickSummary]:
    """Live overflow state for this tick's candidates, plus the skipped-card log lines."""
    if overflow is None:
        return None
    return _kbd.summarize_overflow_tick(
        conn, overflow,
        candidate_ids=[row["id"] for row in rows],
        routed_ids=result.acer_overflow_routed,
        spawned_ids=[entry[0] for entry in result.spawned],
        board=board,
    )


# Late-bound origin namespaces (see module docstring); imported LAST so both modules are
# fully populated before this module binds them.
import hermes_cli.kanban_db as _kb
import hermes_cli.kanban_db_dispatch as _kbd
