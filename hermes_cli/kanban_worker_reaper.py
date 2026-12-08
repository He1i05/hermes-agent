"""The dispatcher's own worker children: the pids a tick may reap, and the wait for them.

POSIX ``waitpid(-1)`` collects ANY child of the gateway — ACP provider processes and background
terminal children too — and booking one of those as a "zombie worker" steals the wait status its
own handler needs. ``_default_spawn`` records the worker it started; :func:`reap_posix` waits on
exactly those pids (never ``-1``).
"""
from __future__ import annotations

import os
from typing import Callable

# ``pid -> None``: workers THIS dispatcher process spawned and has not collected yet.
spawned_worker_pids: dict[int, None] = {}


def register(pid: int) -> None:
    """Record a worker child ``_default_spawn`` started."""
    spawned_worker_pids[int(pid)] = None


def reap_posix(record_exit: Callable[[int, int], None]) -> list[int]:
    """Collect the registered workers that have exited; ``record_exit(pid, wait_status)`` books
    each one. Returns the reaped pids (empty while every worker is still running)."""
    reaped: list[int] = []
    for pid in list(spawned_worker_pids):
        try:
            reaped_pid, status = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            # Not our child any more (already collected elsewhere, or re-parented): forget it.
            spawned_worker_pids.pop(pid, None)
            continue
        if reaped_pid == 0:
            continue
        spawned_worker_pids.pop(pid, None)
        record_exit(reaped_pid, status)
        reaped.append(reaped_pid)
    return reaped
