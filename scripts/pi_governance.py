"""Pi host-governance helpers (D2 of the Pi4 host-governance contract, design t_ae40f826).

One definition of the Pi-safe numbers shared by ``scripts/run_tests_parallel.py``,
``scripts/worker_slots.py`` and ``scripts/pi_governance_units.sh``:

* I4  pytest concurrency ceiling. On a Pi host (``cpu_count <= 4`` and ``CI`` unset) the
      runner default and the shared worker-slot pool are capped at ``PI_TEST_JOBS_CEILING``
      (2). ``-j``/``HERMES_TEST_WORKERS`` above the ceiling is clamped unless
      ``HERMES_TEST_JOBS_OVERRIDE=1`` AND MemAvailable >= 1,500,000 kB AND
      ``/proc/pressure/cpu`` some avg10 <= 30.0; the clamp prints one note.
* I5  tmpfs staging. The per-attempt pytest temp root lives in
      ``/dev/shm/hermes-pytest-<uid>`` only while MemAvailable >= 2,097,152 kB and
      ``/dev/shm`` has >= 1 GiB free; otherwise the disk-backed
      ``/var/tmp/hermes-pytest-<uid>`` root is used.
* I6  no swap-on-disk. Swap use >= 95% refuses tmpfs staging so a full tmpfs cannot push
      the host into paging (this module never creates, resizes or tunes swap).
* I11 accounting placement. ``current_cgroup_scope`` names the slice/scope the runner runs
      in so a run proves it is not inside the gateway's unit cgroup.

Stdlib only and importable on the system python3: callers must not need a provisioned
environment.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

# A Pi 4/5 class host: four (or fewer) hardware threads and not a disposable CI runner.
PI_MAX_CPUS = 4
PI_TEST_JOBS_CEILING = 2

# I4 override guard: only a quiet host with RAM to spare may raise the ceiling.
OVERRIDE_MIN_MEM_AVAILABLE_KB = 1_500_000
OVERRIDE_MAX_CPU_PRESSURE_SOME_AVG10 = 30.0

# I5/I6 tmpfs staging guard.
TMPFS_ROOT = "/dev/shm"
DISK_TMP_ROOT = "/var/tmp"
TMPFS_MIN_MEM_AVAILABLE_KB = 2_097_152  # 2 GiB
TMPFS_MIN_FREE_BYTES = 1024**3  # 1 GiB
TMPFS_MAX_SWAP_USED_PCT = 95.0


def _read_meminfo_field(field: str, path: str = "/proc/meminfo") -> int | None:
    """Read one ``<field>: <value> kB`` line from /proc/meminfo; None when unreadable."""
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return None
    for line in lines:
        key, sep, rest = line.partition(":")
        if sep and key == field:
            parts = rest.split()
            if not parts:
                return None
            try:
                return int(parts[0])
            except ValueError:
                return None
    return None


def mem_available_kb(path: str = "/proc/meminfo") -> int | None:
    """``MemAvailable`` in kB, or None when the host has no readable /proc/meminfo."""
    return _read_meminfo_field("MemAvailable", path)


def swap_used_pct(path: str = "/proc/meminfo") -> float | None:
    """Swap use as a percentage of total swap (0.0 when there is no swap configured)."""
    total = _read_meminfo_field("SwapTotal", path)
    free = _read_meminfo_field("SwapFree", path)
    if total is None or free is None:
        return None
    if total <= 0:
        return 0.0
    return (total - free) / total * 100.0


def cpu_pressure_some_avg10(path: str = "/proc/pressure/cpu") -> float | None:
    """``some avg10=`` from /proc/pressure/cpu (PSI), or None when PSI is unavailable."""
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return None
    for line in lines:
        if not line.startswith("some "):
            continue
        for token in line.split()[1:]:
            key, sep, value = token.partition("=")
            if sep and key == "avg10":
                try:
                    return float(value)
                except ValueError:
                    return None
    return None


def is_pi_host(cpus: int | None = None, env: Mapping[str, str] | None = None) -> bool:
    """True on a Pi-class host: <= 4 hardware threads and ``CI`` unset."""
    environ = os.environ if env is None else env
    if environ.get("CI"):
        return False
    count = os.cpu_count() if cpus is None else cpus
    return count is not None and 0 < count <= PI_MAX_CPUS


def default_workers(cpus: int | None = None, env: Mapping[str, str] | None = None) -> int:
    """Runner default worker count: every CPU under CI, <= 8 elsewhere, <= 2 on a Pi host."""
    environ = os.environ if env is None else env
    count = (os.cpu_count() or 4) if cpus is None else cpus
    if environ.get("CI"):
        return count
    if is_pi_host(count, environ):
        return min(count, PI_TEST_JOBS_CEILING)
    return min(count, 8)


def pool_size(cpus: int | None = None, env: Mapping[str, str] | None = None) -> int:
    """Machine-wide worker-slot pool size: hardware threads, capped to the Pi ceiling."""
    count = max(1, os.cpu_count() or 1) if cpus is None else max(1, cpus)
    if is_pi_host(count, env):
        return min(count, PI_TEST_JOBS_CEILING)
    return count


def jobs_override_allowed(
    env: Mapping[str, str] | None = None,
    *,
    mem_available: int | None = None,
    cpu_pressure: float | None = None,
) -> bool:
    """Whether ``HERMES_TEST_JOBS_OVERRIDE=1`` may raise a Pi host above the ceiling."""
    environ = os.environ if env is None else env
    if environ.get("HERMES_TEST_JOBS_OVERRIDE") != "1":
        return False
    available = mem_available_kb() if mem_available is None else mem_available
    pressure = cpu_pressure_some_avg10() if cpu_pressure is None else cpu_pressure
    if available is None or available < OVERRIDE_MIN_MEM_AVAILABLE_KB:
        return False
    return pressure is not None and pressure <= OVERRIDE_MAX_CPU_PRESSURE_SOME_AVG10


def resolve_jobs(
    requested: int,
    *,
    cpus: int | None = None,
    env: Mapping[str, str] | None = None,
    mem_available: int | None = None,
    cpu_pressure: float | None = None,
) -> tuple[int, str | None]:
    """Clamp a requested ``-j``/``HERMES_TEST_WORKERS`` on a Pi host (D2 I4).

    Returns ``(jobs, note)``: ``note`` is the one line to print when a value was clamped,
    None when the request stands.
    """
    environ = os.environ if env is None else env
    if requested <= PI_TEST_JOBS_CEILING or not is_pi_host(cpus, environ):
        return requested, None
    if jobs_override_allowed(environ, mem_available=mem_available, cpu_pressure=cpu_pressure):
        return requested, None
    note = (
        f"note: -j {requested} clamped to {PI_TEST_JOBS_CEILING} on this Pi host; "
        "HERMES_TEST_JOBS_OVERRIDE=1 is honoured only with "
        f"MemAvailable >= {OVERRIDE_MIN_MEM_AVAILABLE_KB} kB and "
        f"/proc/pressure/cpu some avg10 <= {OVERRIDE_MAX_CPU_PRESSURE_SOME_AVG10:.1f}"
    )
    return PI_TEST_JOBS_CEILING, note


def tmpfs_staging_blocker(
    *,
    mem_available: int | None,
    swap_pct: float | None,
    shm_free_bytes: int | None,
) -> str | None:
    """None when /dev/shm staging is safe (I5 + I6), else a short reason to fall back to disk."""
    if mem_available is None or mem_available < TMPFS_MIN_MEM_AVAILABLE_KB:
        return f"MemAvailable {mem_available} kB < {TMPFS_MIN_MEM_AVAILABLE_KB} kB"
    if swap_pct is not None and swap_pct >= TMPFS_MAX_SWAP_USED_PCT:
        return f"swap used {swap_pct:.1f}% >= {TMPFS_MAX_SWAP_USED_PCT:.0f}%"
    if shm_free_bytes is None or shm_free_bytes < TMPFS_MIN_FREE_BYTES:
        return f"/dev/shm free {shm_free_bytes} B < {TMPFS_MIN_FREE_BYTES} B"
    return None


def _shm_free_bytes(shm_root: str = TMPFS_ROOT) -> int | None:
    try:
        stats = os.statvfs(shm_root)
    except OSError:
        return None
    return stats.f_bavail * stats.f_frsize


def tmpfs_staging_ready() -> bool:
    """Whether the tmpfs staging guard allows /dev/shm right now (probes read live /proc + statvfs)."""
    if os.name == "nt" or not os.path.isdir(TMPFS_ROOT):
        return False
    reason = tmpfs_staging_blocker(
        mem_available=mem_available_kb(),
        swap_pct=swap_used_pct(),
        shm_free_bytes=_shm_free_bytes(),
    )
    return reason is None


def _scratch_root_name() -> str:
    return "hermes-pytest" + (f"-{os.getuid()}" if hasattr(os, "getuid") else "")


def scratch_root_path() -> str:
    """The per-user pytest temp root: ``/dev/shm`` while the I5/I6 guard holds, else disk."""
    name = _scratch_root_name()
    if os.name != "nt" and tmpfs_staging_ready():
        return f"{TMPFS_ROOT}/{name}"
    if os.name == "nt" or not os.path.isdir(DISK_TMP_ROOT):
        return os.path.join(tempfile.gettempdir(), name)
    return f"{DISK_TMP_ROOT}/{name}"


def scratch_root() -> str:
    """``scratch_root_path()``, created; the guard is re-evaluated on every call."""
    root = scratch_root_path()
    os.makedirs(root, exist_ok=True)
    return root


def current_cgroup_scope(cgroup_path: str = "/proc/self/cgroup") -> str | None:
    """The cgroup unit this process runs in (cgroup v2 ``0::`` path's last component)."""
    try:
        lines = Path(cgroup_path).read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return None
    for line in lines:
        if not line.startswith("0::"):
            continue
        parts = [part for part in line[3:].split("/") if part]
        return parts[-1] if parts else None
    return None
