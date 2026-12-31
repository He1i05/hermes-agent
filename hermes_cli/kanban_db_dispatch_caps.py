"""Dispatch cap defaults and running-task counters for ``kanban_db_dispatch``.

Split out of ``hermes_cli.kanban_db_dispatch`` so the dispatcher root stays under its
FILE_LINES cap; origin-resident helpers are reached late-bound via ``_kbd`` so
monkeypatching ``kanban_db_dispatch.<name>`` keeps working. ``kanban_db_dispatch``
re-imports the names at the bottom of the module.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Mapping, Optional


def derive_default_max_in_progress(sample: Optional[Mapping[str, Any]] = None) -> Optional[int]:
    """Memory-derived default for ``kanban.max_in_progress`` when unset:
    ``clamp(MemTotal / MEMORY_GUARD_MB_PER_WORKER, FLOOR, CEILING)``. Returns
    ``None`` (no cap) when total memory is unknown, so macOS/Windows dev
    machines are unaffected.
    """
    if sample is None:
        sample = _kbd._system_memory_sample()
    total_kib = sample.get("mem_total_kib")
    if isinstance(total_kib, bool) or not isinstance(total_kib, int) or total_kib <= 0:
        return None
    workers = (total_kib // 1024) // _kbd.MEMORY_GUARD_MB_PER_WORKER
    return max(_kbd.DERIVED_MAX_IN_PROGRESS_FLOOR, min(workers, _kbd.DERIVED_MAX_IN_PROGRESS_CEILING))


def resolve_max_in_progress(configured: Optional[int]) -> Optional[int]:
    """Effective global concurrency cap: explicit config wins, else the
    memory-derived default. All config-parsing callers route through this so
    both paths agree.
    """
    if configured is not None:
        return configured
    return _kbd.derive_default_max_in_progress()


def count_running_tasks(conn: sqlite3.Connection) -> int:
    """Number of tasks in ``status='running'``.

    Used by the multi-board sweep to count OTHER boards' workers against the
    host-level budget — the memory-derived cap bounds the machine, not the
    board. Fails open to 0 so a broken board doesn't brick dispatch on healthy ones.
    """
    try:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE status = 'running'"
            ).fetchone()[0]
        )
    except Exception:
        return 0


# Late-bound origin namespace (see module docstring); imported LAST so the origin module is
# fully populated before this module binds it.
import hermes_cli.kanban_db_dispatch as _kbd
