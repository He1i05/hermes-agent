"""Bounded retention for per-profile caches and checkpoint stores.

A long-lived multi-profile install accumulates ``profiles/<name>/cache/`` (web
pages, spillover, scratch probe homes) and ``profiles/<name>/checkpoints/``
(one shadow-git snapshot per working directory) with nothing to bound them.
This module is the single owner of that policy: a pure selection layer (unit
tested in ``tests/hermes_cli/test_storage_retention.py``) plus an executor that
is idempotent, dry-run capable, and writes a manifest of every path it removes.

Policy (all knobs live under the ``retention:`` config section, see
``website/docs/user-guide/checkpoints-and-rollback.md``):

* caches — evict top-level entries older than ``max_age_days`` (14) and, when a
  profile still exceeds ``max_profile_mb`` (2048), evict the oldest eligible
  entries until it fits. ``cache/scratch`` probe homes age faster
  (``scratch_max_age_days``, 3) and are additionally bounded per profile by
  ``scratch_cap_mb`` (1024). Nothing younger than ``min_age_hours`` (6) is
  touched. Scratch entries age on their CONTENT clock (``clock: content``, the
  newest regular-file mtime found by one node/depth/time-capped walk); every
  other entry, and any entry whose walk was truncated, ages on its own
  directory mtime (``clock: dir`` restores that for scratch too).
* checkpoints — always keep the newest ``keep_last_projects`` (5) projects,
  delete projects whose ``last_touch`` is older than ``max_age_days`` (7), and
  when the store exceeds ``max_profile_mb`` (500) drop the oldest remaining
  projects until it fits. Nothing younger than ``min_keep_hours`` (12) is
  dropped by the ceiling.
* home GC — install stores under ``installs/`` and unowned throwaway trees
  (``~/tmp-review-*``, ``~/tmp-clones``, ``generation-pool``,
  ``work/recovery-fix``, registered-out ``hermes-agent/.worktrees``) are swept
  too; they belong to no profile, so nothing else ever collect them.

Hard exclusions, enforced in both the selection and the executor:

* a database is protected only while it is LIVE — at a canonical Hermes path
  (``profiles/<name>/state.db*``, ``kanban.db*``), carrying a live database's
  ``(dev, ino)``, or held open by a running process. A copy of a live database
  inside a probe HOME or restore dir is NOT live: it ages out on the directory
  mtime like any other cache content. (Before this rule every temp HOME was
  immortal and the per-profile ceiling freed nothing.)
* never a symlink, and never a path whose real location escapes the profile
  directory (``lstat`` only — ``os.walk(followlinks=False)`` when measuring);
* never a directory that IS a profile HOME;
* never a cache entry named after a kanban card that is not ``done`` or
  ``archived`` — a blocked/todo/running card may still need its scratch. The
  card id (``t_`` + 8 hex) is matched as a delimited token anywhere in the
  name, so ``t_<id>``, ``t_<id>-suffix``, ``t_<id>_suffix`` and prefixed names
  such as ``hermes-verify-t_<id>-x.py`` all protect the entry.
* ``~/.hermes/kanban/**`` and ``~/.hermes/profiles/*/{state.db,...}`` are never
  scanned in the first place: only ``cache/`` and ``checkpoints/`` are roots.

Caches and checkpoints are regenerable by design: the cache holds fetched
pages and probe homes, and checkpoints are rollback history that the next
write recreates. The manifest makes the removed set explicit anyway.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from typing import Callable, Iterable, Mapping, Sequence

CACHE_DIRNAME = "cache"
CHECKPOINTS_DIRNAME = "checkpoints"
# ``cache/scratch`` is the directory probe HOMEs leak into; its children are the
# units to age out, not the directory itself (its mtime tracks every write).
CACHE_EXPANDED_DIRS = frozenset({"scratch"})
INSTALLS_DIRNAME = "installs"
HERMES_CHECKOUT_DIRNAME = "hermes-agent"
# Top-of-home trees nothing owns: every probe/review/restore run leaves one
# behind. Globs match basenames under the user's home; the bare paths are
# relative to the Hermes home.
THROWAWAY_HOME_GLOBS = ("tmp-review-*", "tmp-clones")
THROWAWAY_HERMES_DIRS = ("generation-pool", "work/recovery-fix")
WORKTREES_DIRNAME = ".worktrees"
_DB_BASES = (".db", ".sqlite", ".sqlite3")
_DB_SIDECARS = ("-wal", "-shm", "-journal")
_DB_NAME_PREFIXES = ("state.db", "kanban.db")
# A card id is ``t_`` + 8 hex (``kanban_db.new_task_id``: ``token_hex(4)``). It
# counts only as a whole token, so ``attempt_<id>`` never matches, but any
# non-alphanumeric delimiter (start/end, ``-``, ``_``, ``.``) and any prefix
# (``hermes-verify-``) does.
_CARD_RE = re.compile(r"(?<![0-9A-Za-z])t_([0-9a-f]{8})(?![0-9A-Za-z])")
TERMINAL_CARD_STATUSES = frozenset({"done", "archived"})
_GIT_TIMEOUT = 120
_GC_TIMEOUT = 900


@dataclass(frozen=True)
class CachePolicy:
    """Knobs for ``profiles/<name>/cache`` retention."""

    max_age_days: float = 14.0
    min_age_hours: float = 6.0
    max_bytes: int = 2048 * 1024 * 1024
    # ``cache/scratch`` holds probe HOMEs, not fetched pages: they are worthless
    # the moment the probe ends, so they age out far sooner. 0 = follow
    # ``max_age_days``.
    scratch_max_age_days: float = 3.0
    # ``"content"`` ages scratch entries on the newest regular-file mtime under
    # them; ``"dir"`` is the legacy directory-mtime clock (one-key kill switch).
    clock: str = "content"
    # Per-profile ``cache/scratch`` byte ceiling, independent of the age windows.
    # 0 disables it (same convention as ``max_age_days <= 0``).
    scratch_cap_bytes: int = 1024 * 1024 * 1024
    # Bounds on the content-age walk: per-entry depth, per-sweep nodes and
    # per-sweep wall clock. Hitting any of them degrades that entry to the
    # directory-mtime clock (never below it, so never more aggressive).
    content_walk_max_depth: int = 16
    content_walk_max_nodes: int = 400_000
    content_walk_budget_seconds: float = 60.0


@dataclass(frozen=True)
class HomeGcPolicy:
    """Knobs for the home-level sweeps (``retention.gc`` in ``config.yaml``).

    ``keep_installs`` newest install stores plus every LIVE store are kept
    unconditionally; the rest go once they are ``installs_min_age_hours`` old.
    Throwaway trees go once they are ``throwaway_min_age_days`` old (and never
    younger than ``throwaway_min_age_hours``), which keeps a review/clone dir a
    concurrent worker is still writing to.
    """

    keep_installs: int = 2
    installs_min_age_hours: float = 6.0
    throwaway_min_age_days: float = 3.0
    throwaway_min_age_hours: float = 6.0
    sweep_installs: bool = True
    sweep_throwaways: bool = True


@dataclass(frozen=True)
class CheckpointPolicy:
    """Knobs for ``profiles/<name>/checkpoints`` retention."""

    keep_last_projects: int = 5
    max_age_days: float = 7.0
    min_keep_hours: float = 12.0
    max_bytes: int = 500 * 1024 * 1024


@dataclass(frozen=True)
class CacheEntry:
    path: Path
    size: int
    mtime: float
    # True for a ``cache/scratch`` child: those age on ``scratch_max_age_days``.
    scratch: bool = False
    # Content clock for ``scratch`` entries: newest/oldest regular-file mtime in
    # the subtree. ``None`` = the walk was truncated (or the entry holds no
    # regular file), so the eviction clock falls back to the directory ``mtime``.
    # ``mtime`` itself MUST stay the entry directory's own ``st_mtime``: the
    # executor re-validates it before deleting (``_remove_cache_path``).
    newest_mtime: float | None = None
    oldest_mtime: float | None = None
    scan_complete: bool = True


@dataclass(frozen=True)
class LiveDatabases:
    """The identity of the databases that are actually live on this host.

    ``identities`` are ``(st_dev, st_ino)`` pairs of every canonical live
    database and of every database a running process has open or mapped, so a
    hardlink/copy sharing the inode is still recognised. ``paths`` are the
    realpaths of the canonical live files; ``profile_homes`` the realpaths of
    the profile directories themselves (never a legitimate cache entry).
    """

    identities: frozenset[tuple[int, int]] = frozenset()
    paths: frozenset[str] = frozenset()
    profile_homes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CheckpointProject:
    ref: str
    meta_path: Path
    workdir: str
    last_touch: float
    size: int


@dataclass(frozen=True)
class Decision:
    """One planned removal. ``size`` is the measured (cache) or estimated
    (checkpoint snapshot tree) byte count; ``detail`` carries the ref/workdir."""

    path: Path
    size: int
    mtime: float
    reason: str
    detail: str = ""


@dataclass(frozen=True)
class ProfileReport:
    profile: str
    cache_before: int = 0
    cache_after: int = 0
    cache_removed: int = 0
    checkpoint_before: int = 0
    checkpoint_after: int = 0
    checkpoint_removed: int = 0
    removed_paths: int = 0
    errors: tuple[str, ...] = ()
    # ``cache/scratch`` subtotal for this profile: counted before planning and
    # measured (apply) or projected (dry run) after it.
    scratch_before: int = 0
    scratch_after: int = 0
    # Entries whose content-age walk was truncated and fell back to the
    # directory clock. Degraded is reported, never an error.
    degraded_entries: int = 0


@dataclass(frozen=True)
class HomeGcReport:
    """Outcome of the home-level sweeps (install stores, unowned throwaways)."""

    dry_run: bool
    installs_before: int = 0
    installs_removed: int = 0
    throwaways_removed: int = 0
    removed_bytes: int = 0
    live_installs: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunReport:
    dry_run: bool
    manifest: str
    profiles: tuple[ProfileReport, ...]
    cache_policy: CachePolicy = CachePolicy()
    checkpoint_policy: CheckpointPolicy = CheckpointPolicy()
    errors: tuple[str, ...] = field(default_factory=tuple)
    home_gc: HomeGcReport | None = None
    # ``"<profile>: N entries"`` for every profile whose content-age walk was
    # truncated. Recorded in the manifest; never counted as an error.
    degraded: tuple[str, ...] = ()

    @property
    def home_removed(self) -> int:
        return self.home_gc.removed_bytes if self.home_gc is not None else 0

    @property
    def cache_removed(self) -> int:
        return sum(p.cache_removed for p in self.profiles)

    @property
    def checkpoint_removed(self) -> int:
        return sum(p.checkpoint_removed for p in self.profiles)

    @property
    def removed_paths(self) -> int:
        return sum(p.removed_paths for p in self.profiles)


# ---------------------------------------------------------------------------
# Protection rules
# ---------------------------------------------------------------------------

def is_database_name(name: str) -> bool:
    """True for SQLite databases and their sidecars, incl. ``state.db*``/``kanban.db*``."""
    low = name.lower()
    if low.startswith(_DB_NAME_PREFIXES):
        return True
    base = low
    for sidecar in _DB_SIDECARS:
        if base.endswith(sidecar):
            base = base[: -len(sidecar)]
            break
    if base.endswith(_DB_BASES):
        return True
    # ``foo.db.bak`` style copies of live state.
    return base.endswith(_DB_BASES) or any(f"{ext}." in base for ext in _DB_BASES)


def tree_contains_database(path: Path) -> bool:
    """True when any file in the tree carries a database/sidecar name.

    Only the fail-closed fallback uses this (no live-database inventory was
    supplied). The production decision is :func:`tree_holds_live_database`: a
    name alone is not evidence that a database is live.
    """
    for current, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            if is_database_name(name):
                return True
    return False


def _canonical_database_paths(hermes_home: Path, profile_dirs: Sequence[Path]) -> list[Path]:
    """The paths a live database may occupy: each profile's state.db and the board's."""
    bases = [hermes_home / "kanban.db"]
    bases.extend(profile / "state.db" for profile in profile_dirs)
    out: list[Path] = []
    for base in bases:
        out.append(base)
        out.extend(base.with_name(base.name + sidecar) for sidecar in _DB_SIDECARS)
    return out


def _live_process_paths(proc_root: Path) -> Iterable[str]:
    """Absolute paths a live process holds: cwd/root/exe, every fd, every mapping."""
    for pid_dir in _children(proc_root):
        if not pid_dir.name.isdigit():
            continue
        for direct in ("cwd", "exe", "root"):
            try:
                yield os.readlink(pid_dir / direct)
            except OSError:
                continue
        try:
            fds = list((pid_dir / "fd").iterdir())
        except OSError:
            fds = []
        for fd in fds:
            try:
                yield os.readlink(fd)
            except OSError:
                continue
        try:
            maps = (pid_dir / "maps").read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        for line in maps.splitlines():
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[5].startswith("/"):
                yield parts[5]


def open_database_identities(
    *,
    proc_root: Path = Path("/proc"),
    within: Path | None = None,
) -> frozenset[tuple[int, int]]:
    """``(st_dev, st_ino)`` of every database a live process has open or mapped.

    ``within`` restricts the sweep to paths under that root, so a run that
    scans one Hermes home never touches another's files.
    """
    root_real = os.path.realpath(within) if within is not None else None
    found: set[tuple[int, int]] = set()
    for linked in _live_process_paths(proc_root):
        if not is_database_name(Path(linked).name):
            continue
        if root_real is not None and _below_root(linked, root_real) is None:
            continue
        try:
            st = os.stat(linked)
        except OSError:
            continue
        found.add((st.st_dev, st.st_ino))
    return frozenset(found)


def live_database_inventory(
    hermes_home: Path,
    profile_dirs: Sequence[Path],
    *,
    proc_root: Path = Path("/proc"),
) -> LiveDatabases:
    """Identity of the live databases: canonical paths, their inodes, open holders.

    A probe HOME's ``state.db`` copy matches none of these and therefore ages
    out on its directory mtime like any other cache content.
    """
    paths: set[str] = set()
    identities: set[tuple[int, int]] = set()
    for db in _canonical_database_paths(hermes_home, profile_dirs):
        paths.add(os.path.realpath(db))
        try:
            st = os.stat(db)
        except OSError:
            continue
        identities.add((st.st_dev, st.st_ino))
    if proc_root.is_dir():
        identities |= open_database_identities(proc_root=proc_root, within=hermes_home)
    return LiveDatabases(
        identities=frozenset(identities),
        paths=frozenset(paths),
        profile_homes=frozenset(os.path.realpath(p) for p in profile_dirs),
    )


def tree_holds_live_database(path: Path, live: LiveDatabases) -> bool:
    """True when a file in the tree IS a live database (identity or canonical path)."""
    for current, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            candidate = os.path.join(current, name)
            try:
                st = os.lstat(candidate)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            if (st.st_dev, st.st_ino) in live.identities:
                return True
            if live.paths and os.path.realpath(candidate) in live.paths:
                return True
    return False


def card_id_from_name(name: str) -> str | None:
    """Kanban card id this scratch entry belongs to, or None.

    The id (``t_`` + 8 hex) is matched as a delimited token anywhere in the
    name: ``t_<id>``, ``t_<id>-suffix``, ``t_<id>_suffix`` and prefixed names
    such as ``hermes-verify-t_<id>-x.py`` all resolve to ``t_<id>``.
    """
    match = _CARD_RE.search(name)
    return f"t_{match.group(1)}" if match else None


def _is_live_database_file(st: os.stat_result, path: Path, live: LiveDatabases | None) -> bool:
    """True when ``path`` is a database AND it is live (name-only fails closed)."""
    if not is_database_name(path.name):
        return False
    if live is None:
        return True  # no inventory supplied: every named database stays protected
    if (st.st_dev, st.st_ino) in live.identities:
        return True
    return bool(live.paths) and os.path.realpath(path) in live.paths


def protected_reason(
    path: Path,
    root: Path,
    *,
    live_card_ids: frozenset[str] | None,
    live_databases: LiveDatabases | None = None,
) -> str | None:
    """Why ``path`` must never be removed, or None when it is eligible.

    ``live_card_ids=None`` means the board could not be read: every card-named
    entry is then protected (fail closed, never guess about a live run).

    ``live_databases`` is the host's live-database inventory. A database NAME
    is not a reason to keep a tree — only a live database is (canonical path,
    matching inode, or an open holder). When the inventory is None the check
    fails closed to the old name-only behaviour.
    """
    name = path.name
    try:
        st = os.lstat(path)
    except OSError:
        return "unreadable"
    if stat.S_ISLNK(st.st_mode):
        return "symlink"
    try:
        real = Path(os.path.realpath(path))
        real_root = Path(os.path.realpath(root))
    except (OSError, ValueError):
        return "unresolvable path"
    if real != real_root and real_root not in real.parents:
        return "escapes profile directory"
    if live_databases is not None and str(real) in live_databases.profile_homes:
        return "profile home"
    if _is_live_database_file(st, path, live_databases):
        return "live database"
    if stat.S_ISDIR(st.st_mode):
        if live_databases is None:
            if tree_contains_database(path):
                return "contains database"
        elif tree_holds_live_database(path, live_databases):
            return "contains live database"
    card = card_id_from_name(name)
    if card is not None and (live_card_ids is None or card in live_card_ids):
        return "open kanban card"
    return None


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

def path_bytes(path: Path) -> int:
    """Recursive size using ``lstat``; symlinks are counted as 0 and never followed."""
    try:
        st = os.lstat(path)
    except OSError:
        return 0
    if stat.S_ISREG(st.st_mode):
        return st.st_size
    if not stat.S_ISDIR(st.st_mode):
        return 0
    total = 0
    for current, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                file_st = os.lstat(os.path.join(current, name))
            except OSError:
                continue
            if stat.S_ISREG(file_st.st_mode):
                total += file_st.st_size
    return total


def _age_hours(mtime: float, now: float) -> float:
    return (now - mtime) / 3600.0


# One walk may never spend longer than this, whatever the sweep budget left.
_SCAN_SLICE_SECONDS = 5.0
# Check the clock every this many files, so one flat directory of 50k files
# cannot blow the slice.
_SCAN_FILES_PER_TIME_CHECK = 1024


@dataclass(frozen=True)
class _Scan:
    """What one bounded content-age walk measured for a cache entry."""

    size: int
    oldest_mtime: float | None
    newest_mtime: float | None
    nodes: int
    complete: bool


class _WalkBudget:
    """The nodes and wall clock one retention sweep may spend on content walks.

    Held across every entry of a sweep: ``nodes_left`` shrinks as entries are
    scanned and ``deadline`` is the shared wall-clock stop. Once either is
    exhausted the remaining entries fall back to the directory clock, so a
    degraded sweep is exactly as aggressive as the old one — never more.
    """

    __slots__ = ("deadline", "nodes_left")

    def __init__(self, policy: CachePolicy, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.deadline = clock() + max(0.0, policy.content_walk_budget_seconds)
        self.nodes_left = max(0, policy.content_walk_max_nodes)


def _scan_expired(entry_deadline: float, budget: _WalkBudget) -> bool:
    now = time.monotonic()
    return now > entry_deadline or now > budget.deadline


def _scan_entry(path: Path, policy: CachePolicy, budget: _WalkBudget) -> _Scan:
    """One capped ``os.walk``: byte size plus oldest/newest regular-file mtime.

    Replaces ``path_bytes`` for cache entries (``path_bytes`` still serves the
    other call sites, which need whole-tree sizes and nothing else). Bounded by
    ``content_walk_max_depth`` (per entry), ``content_walk_max_nodes`` (per
    sweep) and ``min(sweep deadline, now + _SCAN_SLICE_SECONDS)`` (per entry).

    Node accounting is per node, not per directory: one node for each visited
    directory plus one for each name in ``files``, decremented from the shared
    budget and checked immediately after each increment. A truncated walk
    therefore ends with ``nodes <= content_walk_max_nodes + 1`` (the node that
    discovered the exhaustion is the +1), which is the bound the tests assert.

    A truncated scan returns ``newest_mtime=None`` and a size that is only a
    lower bound; both errors point at deleting less, never more. Symlinks are
    never followed and never counted (``lstat`` only), matching ``path_bytes``.
    """
    try:
        st = os.lstat(path)
    except OSError:
        return _Scan(0, None, None, 0, False)
    if stat.S_ISLNK(st.st_mode):
        return _Scan(0, None, None, 0, True)
    if not stat.S_ISDIR(st.st_mode):
        if not stat.S_ISREG(st.st_mode):
            return _Scan(0, None, None, 1, True)
        return _Scan(st.st_size, st.st_mtime, st.st_mtime, 1, True)

    max_depth = max(0, policy.content_walk_max_depth)
    if budget.nodes_left < 0:
        # A previous entry already overshot the shared node budget. Refusing to
        # start keeps the sweep bound at ``max_nodes + 1``; walking the root of
        # every remaining entry would spend one node each and make it
        # ``max_nodes + 1 + N_entries``. The entry still ages on its directory
        # mtime, so this is the same fail-safe direction as a truncated walk.
        return _Scan(0, None, None, 0, False)
    entry_deadline = min(budget.deadline, time.monotonic() + _SCAN_SLICE_SECONDS)
    root_parts = len(path.parts)
    size = 0
    oldest: float | None = None
    newest: float | None = None
    scanned = 0
    since_check = 0
    complete = True

    for current, dirs, files in os.walk(path, followlinks=False):
        # Pruning here is what makes the depth cap real: testing the depth after
        # descending would still walk one level too far every time. A pruned
        # subtree means the walk saw only part of the entry, so the content
        # clock is unavailable: degrade to the directory mtime (fail-safe),
        # exactly like the node and time caps below.
        if len(Path(current).parts) - root_parts >= max_depth:
            dirs[:] = []
            complete = False
        scanned += 1
        budget.nodes_left -= 1
        if budget.nodes_left < 0:
            complete = False
            break
        for name in files:
            scanned += 1
            budget.nodes_left -= 1
            if budget.nodes_left < 0:
                complete = False
                break
            try:
                file_st = os.lstat(os.path.join(current, name))
            except OSError:
                continue  # unreadable child contributes nothing; the scan goes on
            if not stat.S_ISREG(file_st.st_mode):
                continue
            size += file_st.st_size
            mtime = file_st.st_mtime
            oldest = mtime if oldest is None else min(oldest, mtime)
            newest = mtime if newest is None else max(newest, mtime)
            since_check += 1
            if since_check >= _SCAN_FILES_PER_TIME_CHECK:
                since_check = 0
                if _scan_expired(entry_deadline, budget):
                    complete = False
                    break
        if not complete:
            break
        if _scan_expired(entry_deadline, budget):
            complete = False
            break

    if not complete:
        # Directory-mtime fallback; the size stays a lower bound of the truth.
        return _Scan(size, None, None, scanned, False)
    return _Scan(size, oldest, newest, scanned, True)


def _clock_mtime(entry: CacheEntry, policy: CachePolicy) -> float:
    """The timestamp the eviction clock reads for one entry.

    ``scratch`` entries age on their content (newest regular-file write) unless
    ``clock: "dir"`` or the walk could not finish; everything else ages on the
    entry directory's own mtime, exactly as before.
    """
    if entry.scratch and policy.clock != "dir" and entry.newest_mtime is not None:
        return entry.newest_mtime
    return entry.mtime


def _cap_label(cap_bytes: int) -> str:
    if cap_bytes >= 1024 * 1024:
        return f"{cap_bytes // (1024 * 1024)} MB"
    return f"{cap_bytes} B"


def _max_age_days(entry: CacheEntry, policy: CachePolicy) -> float:
    """Age window for one entry: ``cache/scratch`` probes expire sooner."""
    if entry.scratch and policy.scratch_max_age_days > 0:
        return policy.scratch_max_age_days
    return policy.max_age_days


def cache_entries(
    cache_dir: Path,
    policy: CachePolicy | None = None,
    budget: _WalkBudget | None = None,
) -> list[CacheEntry]:
    """Top-level cache entries, with ``scratch/`` expanded one level."""
    if not cache_dir.is_dir():
        return []
    policy = policy if policy is not None else CachePolicy()
    budget = budget if budget is not None else _WalkBudget(policy)
    out: list[CacheEntry] = []
    for child in _children(cache_dir):
        if child.name in CACHE_EXPANDED_DIRS and child.is_dir() and not child.is_symlink():
            for grandchild in _children(child):
                entry = _cache_entry(grandchild, policy, budget)
                if entry is not None:
                    out.append(CacheEntry(
                        path=entry.path, size=entry.size, mtime=entry.mtime, scratch=True,
                        newest_mtime=entry.newest_mtime, oldest_mtime=entry.oldest_mtime,
                        scan_complete=entry.scan_complete,
                    ))
        else:
            entry = _cache_entry(child, policy, budget)
            if entry is not None:
                out.append(entry)
    return out


def _children(directory: Path) -> list[Path]:
    try:
        return sorted(directory.iterdir())
    except OSError:
        return []


def _cache_entry(path: Path, policy: CachePolicy, budget: _WalkBudget) -> CacheEntry | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    # ``mtime`` stays the ENTRY DIRECTORY's own st_mtime: the executor refuses a
    # directory whose mtime moved between planning and deletion. The content
    # clock is ``newest_mtime``, read only through ``_clock_mtime``.
    scan = _scan_entry(path, policy, budget)
    return CacheEntry(
        path=path, size=scan.size, mtime=st.st_mtime,
        newest_mtime=scan.newest_mtime, oldest_mtime=scan.oldest_mtime,
        scan_complete=scan.complete,
    )


# ---------------------------------------------------------------------------
# Selection (pure; the unit tests drive these directly)
# ---------------------------------------------------------------------------

def select_cache_evictions(
    entries: Sequence[CacheEntry],
    policy: CachePolicy,
    *,
    now: float,
    protected: frozenset[str] = frozenset(),
) -> tuple[list[Decision], int, int]:
    """Return ``(victims, total_bytes_before, projected_bytes_after)``.

    ``protected`` holds ``str(path)`` values that are never eligible (symlinks,
    databases, card-owned scratch, ...). Entries younger than
    ``policy.min_age_hours`` are never evicted by either rule.
    """
    total_before = sum(entry.size for entry in entries)

    def sort_key(entry: CacheEntry) -> tuple[float, str]:
        return (_clock_mtime(entry, policy), str(entry.path))

    ordered = sorted(entries, key=sort_key)
    eligible = [
        e for e in ordered
        if str(e.path) not in protected and _age_hours(e.mtime, now) >= policy.min_age_hours
    ]
    victims: list[Decision] = []
    chosen: set[str] = set()

    # 1. age rule, on the content clock for scratch entries.
    for entry in eligible:
        max_age_days = _max_age_days(entry, policy)
        if max_age_days <= 0:
            continue
        if _age_hours(_clock_mtime(entry, policy), now) <= max_age_days * 24:
            continue
        victims.append(_decision(entry, f"older than {max_age_days:g} days"))
        chosen.add(str(entry.path))

    # 2. per-root ``cache/scratch`` cap: independent of the age windows, so a
    #    root whose entries all look fresh to the directory clock still sheds.
    #    The sum and the candidates BOTH come from the entries the age rule did
    #    not already take (mirroring ``remaining`` below): counting an
    #    already-chosen victim in the sum but never subtracting it would keep
    #    deleting past the cap. Protected entries are counted, never deleted.
    survivors = [e for e in entries if e.scratch and str(e.path) not in chosen]
    scratch_total = sum(entry.size for entry in survivors)
    if policy.scratch_cap_bytes > 0 and scratch_total > policy.scratch_cap_bytes:
        cap_label = _cap_label(policy.scratch_cap_bytes)
        # A finite list: at most one iteration per surviving scratch entry, so a
        # root that stays over cap (all protected, or size 0) cannot loop.
        for entry in sorted(survivors, key=sort_key):
            if scratch_total <= policy.scratch_cap_bytes:
                break
            if str(entry.path) in protected:
                continue  # counts toward the sum, never a candidate
            if entry.size <= 0:
                continue  # deleting it would free nothing
            if _age_hours(entry.mtime, now) < policy.min_age_hours:
                continue  # same floor as the age rule, on the directory mtime
            victims.append(_decision(
                entry, f"scratch root over {cap_label} (oldest content first)"
            ))
            chosen.add(str(entry.path))
            scratch_total -= entry.size

    # 3. whole-profile ceiling, oldest content first.
    remaining = total_before - sum(v.size for v in victims)
    if policy.max_bytes > 0:
        for entry in eligible:
            if remaining <= policy.max_bytes:
                break
            if str(entry.path) in chosen:
                continue
            victims.append(_decision(entry, "profile byte ceiling (oldest first)"))
            chosen.add(str(entry.path))
            remaining -= entry.size

    return victims, total_before, remaining


def _decision(entry: CacheEntry, reason: str) -> Decision:
    return Decision(path=entry.path, size=entry.size, mtime=entry.mtime, reason=reason)


def select_checkpoint_evictions(
    projects: Sequence[CheckpointProject],
    policy: CheckpointPolicy,
    *,
    now: float,
) -> tuple[list[Decision], int]:
    """Return ``(victims, projected_store_bytes)``.

    The newest ``keep_last_projects`` are untouchable. Beyond them, projects
    older than ``max_age_days`` go first; if the estimated store still exceeds
    ``max_bytes`` the oldest remaining projects go too, never one touched within
    ``min_keep_hours``.
    """
    ordered = sorted(projects, key=lambda p: (p.last_touch, p.ref), reverse=True)
    keep = max(0, policy.keep_last_projects)
    tail = ordered[keep:]
    remaining = sum(p.size for p in projects)
    victims: list[Decision] = []
    chosen: set[str] = set()

    if policy.max_age_days > 0:
        for project in tail:
            if _age_hours(project.last_touch, now) <= policy.max_age_days * 24:
                continue
            victims.append(_project_decision(project, f"untouched for {policy.max_age_days:g} days"))
            chosen.add(project.ref)
            remaining -= project.size

    if policy.max_bytes > 0:
        for project in sorted(tail, key=lambda p: (p.last_touch, p.ref)):
            if remaining <= policy.max_bytes:
                break
            if project.ref in chosen:
                continue
            if project.size <= 0:
                continue  # deleting it would free nothing
            if _age_hours(project.last_touch, now) < policy.min_keep_hours:
                continue
            victims.append(_project_decision(project, "profile byte ceiling (oldest first)"))
            chosen.add(project.ref)
            remaining -= project.size

    return victims, remaining


def _project_decision(project: CheckpointProject, reason: str) -> Decision:
    return Decision(
        path=project.meta_path,
        size=project.size,
        mtime=project.last_touch,
        reason=reason,
        detail=project.ref,
    )


# ---------------------------------------------------------------------------
# Board state
# ---------------------------------------------------------------------------

def open_card_ids(kanban_db: Path) -> frozenset[str] | None:
    """Ids of cards that are not ``done``/``archived``; None when unreadable."""
    if not kanban_db.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{kanban_db}?mode=ro", uri=True, timeout=5)
        try:
            rows = conn.execute("select id, status from tasks").fetchall()
        finally:
            conn.close()
    except (OSError, sqlite3.Error):
        return None
    return frozenset(str(tid) for tid, status in rows if str(status) not in TERMINAL_CARD_STATUSES)


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _CachePlan:
    """What one profile's cache sweep planned, plus its scratch accounting."""

    victims: tuple[Decision, ...]
    cache_before: int
    scratch_before: int
    scratch_after: int
    degraded: int


def _plan_cache(
    profile_dir: Path,
    live_card_ids: frozenset[str] | None,
    policy: CachePolicy,
    now: float,
    live_databases: LiveDatabases | None = None,
    walk_budget: _WalkBudget | None = None,
) -> _CachePlan:
    cache_dir = profile_dir / CACHE_DIRNAME
    entries = cache_entries(cache_dir, policy, walk_budget)
    protected = frozenset(
        str(entry.path)
        for entry in entries
        if protected_reason(
            entry.path, profile_dir,
            live_card_ids=live_card_ids, live_databases=live_databases,
        )
    )
    victims, before, _after = select_cache_evictions(entries, policy, now=now, protected=protected)
    scratch = [entry for entry in entries if entry.scratch]
    removed = {str(victim.path) for victim in victims}
    return _CachePlan(
        victims=tuple(victims),
        cache_before=before,
        scratch_before=sum(entry.size for entry in scratch),
        scratch_after=sum(entry.size for entry in scratch if str(entry.path) not in removed),
        degraded=sum(1 for entry in scratch if not entry.scan_complete),
    )


def _checkpoint_projects(store: Path, base: Path, store_bytes: int) -> list[CheckpointProject]:
    projects_dir = store / "projects"
    if not projects_dir.is_dir():
        return []
    rows: list[tuple[Path, str, float, int]] = []
    for meta_path in sorted(projects_dir.glob("*.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict):
            continue
        last_touch = meta.get("last_touch")
        if not isinstance(last_touch, (int, float)) or isinstance(last_touch, bool):
            continue
        ref = f"refs/hermes/{meta_path.stem}"
        rows.append((meta_path, ref, float(last_touch), _project_tree_bytes(store, ref, base)))
    # Snapshots share git objects, so tree sizes sum to more than the store. Scale the
    # per-project estimate onto the measured store so the cap and the report stay honest.
    tree_total = sum(size for _path, _ref, _touch, size in rows)
    scale = (store_bytes / tree_total) if tree_total else 0.0
    return [
        CheckpointProject(
            ref=ref,
            meta_path=meta_path,
            workdir="",
            last_touch=last_touch,
            size=int(size * scale),
        )
        for meta_path, ref, last_touch, size in rows
    ]


def _project_tree_bytes(store: Path, ref: str, base: Path) -> int:
    """Snapshot content size for one project ref (0 when git cannot report it)."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(store), "ls-tree", "-r", "-l", ref],
            capture_output=True, text=True, timeout=_GIT_TIMEOUT, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    if proc.returncode != 0:
        return 0
    total = 0
    for line in proc.stdout.splitlines():
        try:
            total += int(line.split(None, 3)[3].split()[0])
        except (IndexError, ValueError):
            continue
    return total


def _store_bytes(store: Path) -> int:
    return path_bytes(store)


def _plan_checkpoints(
    profile_dir: Path,
    policy: CheckpointPolicy,
    now: float,
) -> tuple[list[Decision], int, Path | None]:
    base = profile_dir / CHECKPOINTS_DIRNAME
    store = base / "store"
    if not (store / "HEAD").exists():
        return [], path_bytes(base), None
    projects = _checkpoint_projects(store, base, path_bytes(store))
    victims, _projected = select_checkpoint_evictions(projects, policy, now=now)
    return victims, path_bytes(base), store


def _remove_cache_path(path: Path, size: int, mtime: float) -> None:
    """Delete one planned cache entry, refusing anything changed since planning."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise OSError("became a symlink after planning")
    if stat.S_ISDIR(st.st_mode):
        if st.st_mtime != mtime:
            raise OSError("directory changed after planning")
        from utils import rmtree_readonly

        rmtree_readonly(path)
    else:
        if st.st_mtime != mtime or st.st_size != size:
            raise OSError("file changed after planning")
        path.unlink()


def _remove_checkpoint_project(store: Path, decision: Decision) -> None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(store), "update-ref", "-d", decision.detail],
            capture_output=True, text=True, timeout=_GIT_TIMEOUT, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise OSError(f"git update-ref failed: {exc}") from exc
    if proc.returncode != 0 and "cannot lock ref" not in (proc.stderr or ""):
        raise OSError(f"git update-ref -d {decision.detail}: {proc.stderr.strip()}")
    for path in (decision.path, _index_for(decision.path)):
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _index_for(meta_path: Path) -> Path:
    return meta_path.parent.parent / "indexes" / meta_path.stem


def _gc_store(store: Path) -> None:
    subprocess.run(
        ["git", "-C", str(store), "reflog", "expire", "--expire=now", "--all"],
        capture_output=True, text=True, timeout=_GIT_TIMEOUT, check=False,
    )
    subprocess.run(
        ["git", "-C", str(store), "gc", "--prune=now", "--quiet"],
        capture_output=True, text=True, timeout=_GC_TIMEOUT, check=False,
    )


def _apply_checkpoint_plan(
    plan: Sequence[tuple[str, str, Decision]],
    profile: str,
    store: Path,
    manifest_path: Path,
    removed: dict[str, list[str]],
    failures: dict[str, list[str]],
) -> None:
    """Delete one profile's planned projects under the store lock, then reclaim space."""
    from agent.checkpoints.pruning import PruneError, store_lock

    base = store.parent
    try:
        with store_lock(base):
            for kind, owner, decision in plan:
                if kind != "checkpoint" or owner != profile:
                    continue
                try:
                    _remove_checkpoint_project(store, decision)
                except OSError as exc:
                    failures.setdefault(profile, []).append(f"{decision.path}: {exc}")
                    _append_manifest(manifest_path, [
                        f"failed\t{kind}\t{profile}\t{exc}\t{decision.path}"
                    ])
                else:
                    removed.setdefault(profile, []).append(f"{decision.path}\t{decision.size}")
                    _append_manifest(manifest_path, [
                        f"removed\t{kind}\t{profile}\t{decision.size}\t{decision.path}"
                    ])
            _gc_store(store)
    except (PruneError, OSError, subprocess.SubprocessError) as exc:
        failures.setdefault(profile, []).append(f"checkpoint store busy or gc failed: {exc}")


def _write_manifest(
    manifest: Path,
    *,
    header: str,
    plan: Sequence[tuple[str, str, Decision]],
    policy_line: str,
    degraded: Sequence[str] = (),
) -> None:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        header,
        f"# policy: {policy_line}",
    ]
    if degraded:
        lines.append(
            f"# degraded: {'; '.join(degraded)} fell back to the directory-mtime clock"
        )
    lines.append("# bytes\tkind\tprofile\treason\tpath")
    for kind, profile, decision in plan:
        lines.append(f"{decision.size}\t{kind}\t{profile}\t{decision.reason}\t{decision.path}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _append_manifest(manifest: Path, lines: Iterable[str]) -> None:
    with manifest.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line + "\n")


def policy_line(cache_policy: CachePolicy, checkpoint_policy: CheckpointPolicy) -> str:
    return (
        f"caches[max_age_days={cache_policy.max_age_days:g}, "
        f"scratch_max_age_days={cache_policy.scratch_max_age_days:g}, "
        f"min_age_hours={cache_policy.min_age_hours:g}, "
        f"max_profile_mb={cache_policy.max_bytes // (1024 * 1024)}, "
        f"scratch_cap_mb={cache_policy.scratch_cap_bytes // (1024 * 1024)}, "
        f"clock={cache_policy.clock}, "
        f"content_walk[max_depth={cache_policy.content_walk_max_depth}, "
        f"max_nodes={cache_policy.content_walk_max_nodes}, "
        f"budget_seconds={cache_policy.content_walk_budget_seconds:g}]]; "
        f"checkpoints[keep_last_projects={checkpoint_policy.keep_last_projects}, "
        f"max_age_days={checkpoint_policy.max_age_days:g}, "
        f"min_keep_hours={checkpoint_policy.min_keep_hours:g}, "
        f"max_profile_mb={checkpoint_policy.max_bytes // (1024 * 1024)}]"
    )


def run_retention(
    profiles_root: Path,
    *,
    cache_policy: CachePolicy,
    checkpoint_policy: CheckpointPolicy,
    dry_run: bool,
    manifest_path: Path,
    kanban_db: Path | None = None,
    now: float | None = None,
    hermes_home: Path | None = None,
    home_policy: HomeGcPolicy | None = None,
    home: Path | None = None,
    repo_root: Path | None = None,
    proc_root: Path = Path("/proc"),
) -> RunReport:
    """Plan and (unless ``dry_run``) execute retention across every profile.

    Writes ``manifest_path`` with the planned removals BEFORE deleting anything,
    then appends one ``removed``/``failed``/``skipped`` line per path and a
    totals line. Safe to re-run: a second pass plans nothing new.

    ``hermes_home`` (default: the profiles root's parent) anchors the LIVE
    database inventory — only the canonical ``profiles/<name>/state.db`` and
    ``kanban.db`` files, plus what a running process holds open, keep a
    database copy alive; every probe HOME's copy ages out on its mtime.
    ``home_policy`` additionally sweeps the unowned home-level directories
    (install stores, throwaway trees) that no profile owns.
    """
    now = time.time() if now is None else now
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now))
    hermes_home = hermes_home or profiles_root.parent
    live_card_ids = open_card_ids(kanban_db) if kanban_db is not None else None
    profiles = sorted(
        p for p in _children(profiles_root)
        if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")
    )
    live_databases = live_database_inventory(hermes_home, profiles, proc_root=proc_root)

    plan: list[tuple[str, str, Decision]] = []
    cache_before: dict[str, int] = {}
    checkpoint_before: dict[str, int] = {}
    stores: dict[str, Path] = {}
    cache_plans: dict[str, _CachePlan] = {}
    # One node/time budget for every content walk of this sweep: a pathological
    # tree degrades the rest of the sweep to the directory clock instead of
    # running unbounded.
    walk_budget = _WalkBudget(cache_policy)
    for profile_dir in profiles:
        cache_plan = _plan_cache(
            profile_dir, live_card_ids, cache_policy, now, live_databases, walk_budget,
        )
        cache_plans[profile_dir.name] = cache_plan
        checkpoint_victims, checkpoint_total, store = _plan_checkpoints(
            profile_dir, checkpoint_policy, now
        )
        cache_before[profile_dir.name] = cache_plan.cache_before
        checkpoint_before[profile_dir.name] = checkpoint_total
        if store is not None:
            stores[profile_dir.name] = store
        plan.extend(("cache", profile_dir.name, d) for d in cache_plan.victims)
        plan.extend(("checkpoint", profile_dir.name, d) for d in checkpoint_victims)

    degraded = tuple(
        f"{name}: {cache_plans[name].degraded} entries"
        for name in sorted(cache_plans)
        if cache_plans[name].degraded
    )
    header = (
        f"# Hermes profile storage retention — {stamp} — "
        f"{'DRY RUN (nothing deleted)' if dry_run else 'APPLY'}"
    )
    _write_manifest(
        manifest_path,
        header=header,
        plan=plan,
        policy_line=policy_line(cache_policy, checkpoint_policy),
        degraded=degraded,
    )

    removed: dict[str, list[str]] = {}
    failures: dict[str, list[str]] = {}
    if not dry_run:
        for kind, profile, decision in plan:
            if kind != "cache":
                continue
            try:
                _remove_cache_path(decision.path, decision.size, decision.mtime)
            except OSError as exc:
                failures.setdefault(profile, []).append(f"{decision.path}: {exc}")
                _append_manifest(manifest_path, [f"failed\t{kind}\t{profile}\t{exc}\t{decision.path}"])
            else:
                removed.setdefault(profile, []).append(f"{decision.path}\t{decision.size}")
                _append_manifest(manifest_path, [f"removed\t{kind}\t{profile}\t{decision.size}\t{decision.path}"])
        for profile in sorted({p for kind, p, _d in plan if kind == "checkpoint"}):
            _apply_checkpoint_plan(
                plan, profile, stores[profile], manifest_path, removed, failures
            )

    home_report = None
    if home_policy is not None:
        home_report = run_home_gc(
            hermes_home,
            policy=home_policy,
            dry_run=dry_run,
            manifest_path=manifest_path,
            home=home,
            repo_root=repo_root,
            now=now,
            proc_root=proc_root,
        )

    reports: list[ProfileReport] = []
    cache_removed = checkpoint_removed = removed_count = 0
    for profile_dir in profiles:
        name = profile_dir.name
        cache_after = path_bytes(profile_dir / CACHE_DIRNAME)
        checkpoint_after = path_bytes(profile_dir / CHECKPOINTS_DIRNAME)
        cache_delta = max(0, cache_before[name] - cache_after)
        checkpoint_delta = max(0, checkpoint_before[name] - checkpoint_after)
        cache_plan = cache_plans[name]
        scratch_after = cache_plan.scratch_after
        if dry_run:
            cache_delta = sum(d.size for k, p, d in plan if k == "cache" and p == name)
            checkpoint_delta = sum(d.size for k, p, d in plan if k == "checkpoint" and p == name)
        else:
            scratch_after = path_bytes(profile_dir / CACHE_DIRNAME / "scratch")
        cache_removed += cache_delta
        checkpoint_removed += checkpoint_delta
        removed_count += len(removed.get(name, []))
        reports.append(ProfileReport(
            profile=name,
            cache_before=cache_before[name],
            cache_after=cache_after,
            cache_removed=cache_delta,
            checkpoint_before=checkpoint_before[name],
            checkpoint_after=checkpoint_after,
            checkpoint_removed=checkpoint_delta,
            removed_paths=len(removed.get(name, [])),
            errors=tuple(failures.get(name, [])),
            scratch_before=cache_plan.scratch_before,
            scratch_after=scratch_after,
            degraded_entries=cache_plan.degraded,
        ))

    _append_manifest(manifest_path, [
        f"# totals: cache_removed={cache_removed} checkpoint_removed={checkpoint_removed} "
        f"home_removed={home_report.removed_bytes if home_report else 0} "
        f"paths={len(plan)} executed={removed_count}"
    ])
    errors = [line for lines in failures.values() for line in lines]
    if home_report is not None:
        errors.extend(home_report.errors)
    return RunReport(
        dry_run=dry_run,
        manifest=str(manifest_path),
        profiles=tuple(reports),
        cache_policy=cache_policy,
        checkpoint_policy=checkpoint_policy,
        errors=tuple(errors),
        home_gc=home_report,
        degraded=degraded,
    )


def format_report(report: RunReport) -> str:
    """One-line-per-profile summary for the CLI and cron output."""
    mode = "DRY RUN" if report.dry_run else "APPLIED"
    lines = [f"profile storage retention ({mode}) — manifest: {report.manifest}"]
    for profile in report.profiles:
        lines.append(
            f"  {profile.profile}: cache {_mb(profile.cache_before)} → {_mb(profile.cache_after)} MB "
            f"({_mb(profile.cache_removed)} MB removed), checkpoints "
            f"{_mb(profile.checkpoint_before)} → {_mb(profile.checkpoint_after)} MB "
            f"({_mb(profile.checkpoint_removed)} MB removed), paths {profile.removed_paths}"
        )
        if report.cache_policy.max_bytes and profile.cache_after > report.cache_policy.max_bytes:
            lines.append(
                "    over cache ceiling: every remaining entry is protected (live database,"
                " symlink, open card) or younger than min_age_hours"
            )
        cap_bytes = report.cache_policy.scratch_cap_bytes
        if cap_bytes > 0:
            state = (
                "over cap: every remaining entry is protected or younger than min_age_hours"
                if profile.scratch_after > cap_bytes
                else "under cap"
            )
            lines.append(
                f"    scratch {_mb(profile.scratch_before)} → {_mb(profile.scratch_after)} MB "
                f"/ cap {_cap_label(cap_bytes)} ({state})"
            )
        if profile.degraded_entries:
            lines.append(
                f"    degraded: {profile.degraded_entries} entries fell back to the "
                "dir-mtime clock (content-walk nodes/time budget)"
            )
        if report.checkpoint_policy.max_bytes and profile.checkpoint_after > report.checkpoint_policy.max_bytes:
            lines.append(
                "    over checkpoint ceiling: the remaining projects are the newest keep_last_projects,"
                " younger than min_keep_hours, or share their objects with a kept snapshot"
            )
        for error in profile.errors:
            lines.append(f"    ERROR: {error}")
    home = report.home_gc
    if home is not None:
        verb = "would remove" if report.dry_run else "removed"
        lines.append(
            f"  home gc: installs {_mb(home.installs_before)} MB, {len(home.live_installs)} live store(s)"
            f" {verb} {home.installs_removed}, throwaways {verb} {home.throwaways_removed}"
            f" ({_mb(home.removed_bytes)} MB)"
        )
        for error in home.errors:
            lines.append(f"    ERROR: {error}")
    lines.append(
        f"  total: cache {_mb(report.cache_removed)} MB + checkpoints "
        f"{_mb(report.checkpoint_removed)} MB + home gc {_mb(report.home_removed)} MB = "
        f"{_mb(report.cache_removed + report.checkpoint_removed + report.home_removed)} MB"
    )
    return "\n".join(lines)


def _mb(value: int) -> int:
    return round(value / (1024 * 1024))


# ---------------------------------------------------------------------------
# Home-level GC: install stores, unowned throwaways, registered worktrees
# ---------------------------------------------------------------------------

def _below_root(path: str, root_real: str) -> str | None:
    """First path component of ``path`` when it lives under ``root_real``.

    The string prefix is checked first so a ``/proc`` sweep never resolves (or
    stats) a path outside the tree it is asking about.
    """
    if not path:
        return None
    path = path.removesuffix(" (deleted)")
    if not path.startswith(root_real + os.sep):
        return None
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError):
        return None
    if real == root_real or not real.startswith(root_real + os.sep):
        return None
    return real[len(root_real) + 1 :].split(os.sep, 1)[0]


def _symlinks_under(root: Path, max_depth: int = 3) -> Iterable[str]:
    """Paths of symlinks within ``max_depth`` of ``root`` (never followed)."""
    if not root.is_dir():
        return
    base_depth = len(root.parts)
    for current, dirs, files in os.walk(root, followlinks=False):
        here = Path(current)
        if len(here.parts) - base_depth >= max_depth:
            dirs[:] = []
        for name in files + dirs:
            candidate = here / name
            if candidate.is_symlink():
                yield str(candidate)


def live_install_stores(
    installs_root: Path,
    hermes_home: Path,
    *,
    proc_root: Path = Path("/proc"),
) -> frozenset[str]:
    """Store names a live process maps/holds, a symlink points into, or this process runs from."""
    root_real = os.path.realpath(installs_root)
    names: set[str] = set()
    # This process's own installation (sys.prefix / sys.path): the strongest
    # signal, and the only one left when /proc is unreadable.
    for entry in (sys.prefix, sys.exec_prefix, sys.base_prefix, *sys.path):
        name = _below_root(os.path.realpath(entry), root_real) if entry else None
        if name:
            names.add(name)
    for linked in _live_process_paths(proc_root):
        name = _below_root(linked, root_real)
        if name:
            names.add(name)
    for link in _symlinks_under(hermes_home):
        try:
            target = os.readlink(link)
        except OSError:
            continue
        name = _below_root(target, root_real)
        if name:
            names.add(name)
    return frozenset(names)


def registered_worktree_paths(repo_root: Path) -> frozenset[str] | None:
    """Realpaths of the worktrees git has registered; None when git cannot answer."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "worktree", "list", "--porcelain"],
            capture_output=True, text=True, timeout=_GIT_TIMEOUT, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return frozenset(
        os.path.realpath(line[len("worktree "):].strip())
        for line in proc.stdout.splitlines()
        if line.startswith("worktree ")
    )


def prune_git_worktrees(repo_root: Path) -> None:
    """Drop git's administrative entries for worktree dirs that no longer exist."""
    subprocess.run(
        ["git", "-C", str(repo_root), "worktree", "prune"],
        capture_output=True, text=True, timeout=_GIT_TIMEOUT, check=False,
    )


def select_install_evictions(
    stores: Sequence[CacheEntry],
    policy: HomeGcPolicy,
    *,
    now: float,
    live: frozenset[str] = frozenset(),
) -> list[Decision]:
    """Superseded install stores: keep LIVE ones plus the ``keep_installs`` newest."""
    ordered = sorted(stores, key=lambda e: (e.mtime, e.path.name), reverse=True)
    keep = {entry.path.name for entry in ordered[: max(0, policy.keep_installs)]}
    keep |= set(live)
    victims: list[Decision] = []
    for entry in ordered:
        if entry.path.name in keep:
            continue
        if entry.size <= 0:
            continue
        if _age_hours(entry.mtime, now) < policy.installs_min_age_hours:
            continue
        victims.append(_decision(
            entry,
            f"superseded install store (keeping {len(keep)} live/newest stores)",
        ))
    return victims


def select_throwaway_evictions(
    entries: Sequence[CacheEntry],
    policy: HomeGcPolicy,
    *,
    now: float,
) -> list[Decision]:
    """Unowned trees past ``throwaway_min_age_days``, never one still being written."""
    victims: list[Decision] = []
    for entry in entries:
        age = _age_hours(entry.mtime, now)
        if age < policy.throwaway_min_age_hours:
            continue
        if policy.throwaway_min_age_days > 0 and age <= policy.throwaway_min_age_days * 24:
            continue
        if entry.size <= 0:
            continue
        victims.append(_decision(entry, "unowned throwaway directory"))
    return victims


def _home_gc_entries(paths: Iterable[Path], root: Path) -> list[CacheEntry]:
    """Top-level entries under ``root`` that are real directories, never symlinks."""
    out: list[CacheEntry] = []
    for path in paths:
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if not stat.S_ISDIR(st.st_mode):
            continue
        real = Path(os.path.realpath(path))
        if real != Path(os.path.realpath(root)):
            try:
                real.relative_to(Path(os.path.realpath(root)))
            except ValueError:
                continue
        out.append(CacheEntry(path=path, size=path_bytes(path), mtime=st.st_mtime))
    return out


def _throwaway_entries(home: Path, hermes_home: Path) -> list[CacheEntry]:
    entries: list[CacheEntry] = []
    for pattern in THROWAWAY_HOME_GLOBS:
        entries.extend(_home_gc_entries(sorted(home.glob(pattern)), home))
    for relative in THROWAWAY_HERMES_DIRS:
        candidate = hermes_home / relative
        entries.extend(_home_gc_entries([candidate], hermes_home))
    return entries


def _worktree_entries(repo_root: Path) -> tuple[list[CacheEntry], bool]:
    """Unregistered dirs under ``<repo>/.worktrees``; second value is "safe to plan"."""
    root = repo_root / WORKTREES_DIRNAME
    if not root.is_dir():
        return [], False
    registered = registered_worktree_paths(repo_root)
    if registered is None:
        return [], False  # git cannot answer: never guess about a worktree
    candidates = [
        child for child in _children(root)
        if os.path.realpath(child) not in registered and not child.name.startswith(".")
    ]
    return _home_gc_entries(candidates, root), True


def run_home_gc(
    hermes_home: Path,
    *,
    policy: HomeGcPolicy,
    dry_run: bool,
    manifest_path: Path | None = None,
    home: Path | None = None,
    repo_root: Path | None = None,
    now: float | None = None,
    proc_root: Path = Path("/proc"),
) -> HomeGcReport:
    """Sweep the directories no profile owns: install stores and throwaway trees.

    Installs keep the live store plus the ``keep_installs`` newest; worktree
    dirs are removed only when git does not register them (a registered, in-use
    worktree is never touched, and ``git worktree prune`` runs first).
    """
    now = time.time() if now is None else now
    home = home or hermes_home.parent
    repo_root = repo_root or hermes_home / HERMES_CHECKOUT_DIRNAME
    plan: list[tuple[str, Decision]] = []
    live: frozenset[str] = frozenset()
    installs_before = 0

    if policy.sweep_installs:
        installs_root = hermes_home / INSTALLS_DIRNAME
        if installs_root.is_dir():
            live = live_install_stores(installs_root, hermes_home, proc_root=proc_root)
            stores = _home_gc_entries(_children(installs_root), installs_root)
            installs_before = sum(entry.size for entry in stores)
            plan.extend(
                ("installs", decision)
                for decision in select_install_evictions(stores, policy, now=now, live=live)
            )

    if policy.sweep_throwaways:
        plan.extend(
            ("throwaway", decision)
            for decision in select_throwaway_evictions(
                _throwaway_entries(home, hermes_home), policy, now=now,
            )
        )
        worktrees, safe = _worktree_entries(repo_root)
        if safe:
            plan.extend(
                ("worktree", decision)
                for decision in select_throwaway_evictions(worktrees, policy, now=now)
            )

    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now))
        _append_manifest(manifest_path, [
            f"# Hermes home GC — {stamp} — "
            f"{'DRY RUN (nothing deleted)' if dry_run else 'APPLY'}",
            f"# policy: {home_gc_policy_line(policy)}",
            "# bytes\tkind\tprofile\treason\tpath",
            *(f"{d.size}\t{kind}\thome\t{d.reason}\t{d.path}" for kind, d in plan),
        ])

    removed_bytes = 0
    removed_installs = 0
    removed_throwaways = 0
    errors: list[str] = []
    if not dry_run:
        if policy.sweep_throwaways and (repo_root / WORKTREES_DIRNAME).is_dir():
            prune_git_worktrees(repo_root)
        for kind, decision in plan:
            try:
                _remove_cache_path(decision.path, decision.size, decision.mtime)
            except OSError as exc:
                errors.append(f"{decision.path}: {exc}")
                if manifest_path is not None:
                    _append_manifest(manifest_path, [
                        f"failed\t{kind}\thome\t{exc}\t{decision.path}"
                    ])
                continue
            removed_bytes += decision.size
            if kind == "installs":
                removed_installs += 1
            else:
                removed_throwaways += 1
            if manifest_path is not None:
                _append_manifest(manifest_path, [
                    f"removed\t{kind}\thome\t{decision.size}\t{decision.path}"
                ])
        if policy.sweep_throwaways and (repo_root / WORKTREES_DIRNAME).is_dir():
            prune_git_worktrees(repo_root)

    return HomeGcReport(
        dry_run=dry_run,
        installs_before=installs_before,
        installs_removed=removed_installs,
        throwaways_removed=removed_throwaways,
        removed_bytes=removed_bytes,
        live_installs=tuple(sorted(live)),
        errors=tuple(errors),
    )


def home_gc_policy_line(policy: HomeGcPolicy) -> str:
    return (
        f"gc[keep_installs={policy.keep_installs}, "
        f"installs_min_age_hours={policy.installs_min_age_hours:g}, "
        f"throwaway_max_age_days={policy.throwaway_min_age_days:g}, "
        f"throwaway_min_age_hours={policy.throwaway_min_age_hours:g}]"
    )


# ---------------------------------------------------------------------------
# Config plumbing
# ---------------------------------------------------------------------------

def _int(value: object, default: int) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _float(value: object, default: float) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "no", "off"}
    return default if value is None else bool(value)


def policies_from_config(section: Mapping[str, object] | None) -> tuple[CachePolicy, CheckpointPolicy]:
    """Build both policies from the ``retention:`` config section (defaults on anything odd)."""
    section = section or {}
    caches = section.get("caches") if isinstance(section, Mapping) else None
    checkpoints = section.get("checkpoints") if isinstance(section, Mapping) else None
    caches = caches if isinstance(caches, Mapping) else {}
    checkpoints = checkpoints if isinstance(checkpoints, Mapping) else {}
    # Whitelist, not ``_str``: anything but an explicit ``"dir"`` means the
    # content clock, so a typo can never silently age on the broken clock.
    clock_value = caches.get("clock")
    clock = "dir" if isinstance(clock_value, str) and clock_value.strip().lower() == "dir" else "content"
    cache_policy = CachePolicy(
        max_age_days=_float(caches.get("max_age_days"), 14.0),
        min_age_hours=_float(caches.get("min_age_hours"), 6.0),
        max_bytes=_int(caches.get("max_profile_mb"), 2048) * 1024 * 1024,
        scratch_max_age_days=_float(caches.get("scratch_max_age_days"), 3.0),
        clock=clock,
        scratch_cap_bytes=_int(caches.get("scratch_cap_mb"), 1024) * 1024 * 1024,
        content_walk_max_depth=_int(caches.get("content_walk_max_depth"), 16),
        content_walk_max_nodes=_int(caches.get("content_walk_max_nodes"), 400_000),
        content_walk_budget_seconds=_float(caches.get("content_walk_budget_seconds"), 60.0),
    )
    checkpoint_policy = CheckpointPolicy(
        keep_last_projects=_int(checkpoints.get("keep_last_projects"), 5),
        max_age_days=_float(checkpoints.get("max_age_days"), 7.0),
        min_keep_hours=_float(checkpoints.get("min_keep_hours"), 12.0),
        max_bytes=_int(checkpoints.get("max_profile_mb"), 500) * 1024 * 1024,
    )
    return cache_policy, checkpoint_policy


def gc_policy_from_config(section: Mapping[str, object] | None) -> HomeGcPolicy:
    """Build the home-level GC policy from ``retention.gc`` (defaults on anything odd)."""
    section = section or {}
    gc = section.get("gc") if isinstance(section, Mapping) else None
    gc = gc if isinstance(gc, Mapping) else {}
    return HomeGcPolicy(
        keep_installs=_int(gc.get("keep_installs"), 2),
        installs_min_age_hours=_float(gc.get("installs_min_age_hours"), 6.0),
        throwaway_min_age_days=_float(gc.get("throwaway_max_age_days"), 3.0),
        throwaway_min_age_hours=_float(gc.get("throwaway_min_age_hours"), 6.0),
        sweep_installs=_bool(gc.get("sweep_installs"), True),
        sweep_throwaways=_bool(gc.get("sweep_throwaways"), True),
    )


def remove_summary_paths(manifest: Path) -> list[str]:
    """Paths recorded in a manifest (used by the regression test for idempotence)."""
    out: list[str] = []
    try:
        lines = manifest.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return out
    for line in lines:
        if line.startswith("#") or not line:
            continue
        parts = line.split("\t")
        if len(parts) >= 5 and parts[0] in {"removed", "failed"}:
            out.append(parts[4])
    return out


__all__ = [
    "CacheEntry", "CachePolicy", "CheckpointPolicy", "CheckpointProject", "Decision",
    "HomeGcPolicy", "HomeGcReport", "LiveDatabases", "ProfileReport", "RunReport",
    "cache_entries", "card_id_from_name", "format_report", "gc_policy_from_config",
    "home_gc_policy_line", "is_database_name", "live_database_inventory",
    "live_install_stores", "open_card_ids", "open_database_identities", "path_bytes",
    "policies_from_config", "policy_line", "protected_reason",
    "registered_worktree_paths", "run_home_gc", "run_retention",
    "select_cache_evictions", "select_checkpoint_evictions", "select_install_evictions",
    "select_throwaway_evictions",
]
