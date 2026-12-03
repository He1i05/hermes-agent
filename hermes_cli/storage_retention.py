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
  entries until it fits. Nothing younger than ``min_age_hours`` (6) is touched.
* checkpoints — always keep the newest ``keep_last_projects`` (5) projects,
  delete projects whose ``last_touch`` is older than ``max_age_days`` (7), and
  when the store exceeds ``max_profile_mb`` (500) drop the oldest remaining
  projects until it fits. Nothing younger than ``min_keep_hours`` (12) is
  dropped by the ceiling.

Hard exclusions, enforced in both the selection and the executor:

* never a database: ``*.db``, ``*.sqlite``, ``*.sqlite3`` and their
  ``-wal``/``-shm``/``-journal`` sidecars, nor anything named ``state.db*`` or
  ``kanban.db*`` (the probe leftovers those names cover are live state);
* never a symlink, and never a path whose real location escapes the profile
  directory (``lstat`` only — ``os.walk(followlinks=False)`` when measuring);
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
import time
from typing import Iterable, Mapping, Sequence

CACHE_DIRNAME = "cache"
CHECKPOINTS_DIRNAME = "checkpoints"
# ``cache/scratch`` is the directory probe HOMEs leak into; its children are the
# units to age out, not the directory itself (its mtime tracks every write).
CACHE_EXPANDED_DIRS = frozenset({"scratch"})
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


@dataclass(frozen=True)
class RunReport:
    dry_run: bool
    manifest: str
    profiles: tuple[ProfileReport, ...]
    cache_policy: CachePolicy = CachePolicy()
    checkpoint_policy: CheckpointPolicy = CheckpointPolicy()
    errors: tuple[str, ...] = field(default_factory=tuple)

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
    """True when any file in the tree is a database/sidecar name (names only, no follow)."""
    for current, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            if is_database_name(name):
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


def protected_reason(
    path: Path,
    root: Path,
    *,
    live_card_ids: frozenset[str] | None,
) -> str | None:
    """Why ``path`` must never be removed, or None when it is eligible.

    ``live_card_ids=None`` means the board could not be read: every card-named
    entry is then protected (fail closed, never guess about a live run).
    """
    name = path.name
    try:
        st = os.lstat(path)
    except OSError:
        return "unreadable"
    if stat.S_ISLNK(st.st_mode):
        return "symlink"
    if is_database_name(name):
        return "database"
    if stat.S_ISDIR(st.st_mode) and tree_contains_database(path):
        return "contains database"
    try:
        real = Path(os.path.realpath(path))
        real_root = Path(os.path.realpath(root))
        if real != real_root and real_root not in real.parents:
            return "escapes profile directory"
    except (OSError, ValueError):
        return "unresolvable path"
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


def cache_entries(cache_dir: Path) -> list[CacheEntry]:
    """Top-level cache entries, with ``scratch/`` expanded one level."""
    if not cache_dir.is_dir():
        return []
    out: list[CacheEntry] = []
    for child in _children(cache_dir):
        if child.name in CACHE_EXPANDED_DIRS and child.is_dir() and not child.is_symlink():
            for grandchild in _children(child):
                out.append(_cache_entry(grandchild))
        else:
            out.append(_cache_entry(child))
    return [e for e in out if e is not None]


def _children(directory: Path) -> list[Path]:
    try:
        return sorted(directory.iterdir())
    except OSError:
        return []


def _cache_entry(path: Path) -> CacheEntry | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return CacheEntry(path=path, size=path_bytes(path), mtime=st.st_mtime)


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
    ordered = sorted(entries, key=lambda e: (e.mtime, str(e.path)))
    eligible = [
        e for e in ordered
        if str(e.path) not in protected and _age_hours(e.mtime, now) >= policy.min_age_hours
    ]
    victims: list[Decision] = []
    chosen: set[str] = set()

    if policy.max_age_days > 0:
        for entry in eligible:
            if _age_hours(entry.mtime, now) <= policy.max_age_days * 24:
                continue
            victims.append(_decision(entry, f"older than {policy.max_age_days:g} days"))
            chosen.add(str(entry.path))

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

def _plan_cache(
    profile_dir: Path,
    live_card_ids: frozenset[str] | None,
    policy: CachePolicy,
    now: float,
) -> tuple[list[Decision], int]:
    cache_dir = profile_dir / CACHE_DIRNAME
    entries = cache_entries(cache_dir)
    protected = frozenset(
        str(entry.path)
        for entry in entries
        if protected_reason(entry.path, profile_dir, live_card_ids=live_card_ids)
    )
    victims, before, _after = select_cache_evictions(entries, policy, now=now, protected=protected)
    return victims, before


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
) -> None:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        header,
        f"# policy: {policy_line}",
        "# bytes\tkind\tprofile\treason\tpath",
    ]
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
        f"min_age_hours={cache_policy.min_age_hours:g}, "
        f"max_profile_mb={cache_policy.max_bytes // (1024 * 1024)}]; "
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
) -> RunReport:
    """Plan and (unless ``dry_run``) execute retention across every profile.

    Writes ``manifest_path`` with the planned removals BEFORE deleting anything,
    then appends one ``removed``/``failed``/``skipped`` line per path and a
    totals line. Safe to re-run: a second pass plans nothing new.
    """
    now = time.time() if now is None else now
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now))
    live_card_ids = open_card_ids(kanban_db) if kanban_db is not None else None
    profiles = sorted(
        p for p in _children(profiles_root)
        if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")
    )

    plan: list[tuple[str, str, Decision]] = []
    cache_before: dict[str, int] = {}
    checkpoint_before: dict[str, int] = {}
    stores: dict[str, Path] = {}
    for profile_dir in profiles:
        cache_victims, cache_total = _plan_cache(profile_dir, live_card_ids, cache_policy, now)
        checkpoint_victims, checkpoint_total, store = _plan_checkpoints(
            profile_dir, checkpoint_policy, now
        )
        cache_before[profile_dir.name] = cache_total
        checkpoint_before[profile_dir.name] = checkpoint_total
        if store is not None:
            stores[profile_dir.name] = store
        plan.extend(("cache", profile_dir.name, d) for d in cache_victims)
        plan.extend(("checkpoint", profile_dir.name, d) for d in checkpoint_victims)

    header = (
        f"# Hermes profile storage retention — {stamp} — "
        f"{'DRY RUN (nothing deleted)' if dry_run else 'APPLY'}"
    )
    _write_manifest(
        manifest_path,
        header=header,
        plan=plan,
        policy_line=policy_line(cache_policy, checkpoint_policy),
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

    reports: list[ProfileReport] = []
    cache_removed = checkpoint_removed = removed_count = 0
    for profile_dir in profiles:
        name = profile_dir.name
        cache_after = path_bytes(profile_dir / CACHE_DIRNAME)
        checkpoint_after = path_bytes(profile_dir / CHECKPOINTS_DIRNAME)
        cache_delta = max(0, cache_before[name] - cache_after)
        checkpoint_delta = max(0, checkpoint_before[name] - checkpoint_after)
        if dry_run:
            cache_delta = sum(d.size for k, p, d in plan if k == "cache" and p == name)
            checkpoint_delta = sum(d.size for k, p, d in plan if k == "checkpoint" and p == name)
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
        ))

    _append_manifest(manifest_path, [
        f"# totals: cache_removed={cache_removed} checkpoint_removed={checkpoint_removed} "
        f"paths={len(plan)} executed={removed_count}"
    ])
    return RunReport(
        dry_run=dry_run,
        manifest=str(manifest_path),
        profiles=tuple(reports),
        cache_policy=cache_policy,
        checkpoint_policy=checkpoint_policy,
        errors=tuple(line for lines in failures.values() for line in lines),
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
                "    over cache ceiling: every remaining entry is protected (database, symlink,"
                " open card) or younger than min_age_hours"
            )
        if report.checkpoint_policy.max_bytes and profile.checkpoint_after > report.checkpoint_policy.max_bytes:
            lines.append(
                "    over checkpoint ceiling: the remaining projects are the newest keep_last_projects,"
                " younger than min_keep_hours, or share their objects with a kept snapshot"
            )
        for error in profile.errors:
            lines.append(f"    ERROR: {error}")
    lines.append(
        f"  total: cache {_mb(report.cache_removed)} MB + checkpoints "
        f"{_mb(report.checkpoint_removed)} MB = "
        f"{_mb(report.cache_removed + report.checkpoint_removed)} MB"
    )
    return "\n".join(lines)


def _mb(value: int) -> int:
    return round(value / (1024 * 1024))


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


def policies_from_config(section: Mapping[str, object] | None) -> tuple[CachePolicy, CheckpointPolicy]:
    """Build both policies from the ``retention:`` config section (defaults on anything odd)."""
    section = section or {}
    caches = section.get("caches") if isinstance(section, Mapping) else None
    checkpoints = section.get("checkpoints") if isinstance(section, Mapping) else None
    caches = caches if isinstance(caches, Mapping) else {}
    checkpoints = checkpoints if isinstance(checkpoints, Mapping) else {}
    cache_policy = CachePolicy(
        max_age_days=_float(caches.get("max_age_days"), 14.0),
        min_age_hours=_float(caches.get("min_age_hours"), 6.0),
        max_bytes=_int(caches.get("max_profile_mb"), 2048) * 1024 * 1024,
    )
    checkpoint_policy = CheckpointPolicy(
        keep_last_projects=_int(checkpoints.get("keep_last_projects"), 5),
        max_age_days=_float(checkpoints.get("max_age_days"), 7.0),
        min_keep_hours=_float(checkpoints.get("min_keep_hours"), 12.0),
        max_bytes=_int(checkpoints.get("max_profile_mb"), 500) * 1024 * 1024,
    )
    return cache_policy, checkpoint_policy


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
    "ProfileReport", "RunReport",
    "cache_entries", "card_id_from_name", "format_report", "is_database_name", "open_card_ids",
    "path_bytes", "policies_from_config", "policy_line", "protected_reason",
    "run_retention", "select_cache_evictions", "select_checkpoint_evictions",
]
