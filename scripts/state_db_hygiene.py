#!/usr/bin/env python3
"""Offline ``state.db`` hygiene: ``delivery_obligations`` parity, orphan admission metadata and orphan lock cleanup.

Three bounded, idempotent, dry-run-by-default maintenance operations that stay
outside the live prune path (card t_f1c60e21, design §3 and §7; meta-orphans card t_8d48473a):

* **Schema parity** -- the gateway delivery ledger's ``delivery_obligations``
  table is created lazily (``persistence/sqlite/gateway/_delivery_ledger.py``
  ``_ensure_obligations_table``) so the default store has it and the profile
  stores did not.  This tool compares every profile store's ``PRAGMA
  table_info`` to the default store's exact column list (names, types, order)
  and, with ``--apply``, creates the missing table on a profile store from the
  canonical 15-column DDL after a per-store copy backup + integrity check,
  behind a live-holder refusal, with 0 rows.  The default store is never
  modified and an existing table is never altered (a column mismatch is
  reported, not "fixed").
* **Orphan lock cleanup** -- 0-byte ``flock`` lock files whose owner resource
  is gone.  A live store's lock file is NEVER unlinked (``<db>.auto-maintenance.lock``,
  ``.fts_rebuild.lock``, ``.quarantine.lock``, ``.repair.lock``): unlinking a held
  flock lets a second opener take a new inode and breaks mutual exclusion.  The
  general home lock files (outboxes, skills, cron fire locks) are out of scope.
  Candidates are only recovery leftovers (``recovered-state*.db*.lock`` and a
  0-byte ``recovered-state-partial.db-wal`` with no data file), a stale
  ``.hermes-update-in-progress.lock`` (no live ``hermes update`` process), and a
  ``<owner>.lock`` beside a missing owner under ``profiles/`` or ``installs/``.
  Each candidate must be older than 14 days, referenced by no ``/proc/*/fd``,
  absent from ``/proc/locks``, and at most 100 are unlinked per run.
* **Orphan admission metadata** -- ``state_meta`` keys in the admission families
  (``gateway.admission.result.v1.*``, ``gateway.admission.wait.v1.*``,
  ``gateway.steer_evidence.v1.*``) whose admission id a ``session_admissions``
  row no longer names and that have no ``gateway.terminal_admission.v1.<id>``
  retired tombstone, so no exact retry can still replay them.  With ``--apply``
  a store with orphans is first integrity-checked and copied (``sqlite3``
  backup API, consistent under a live writer) into a verified backup, the
  candidate set is read from that backup so the copy provably holds every key
  it deletes, and deletes run in bounded ``BEGIN IMMEDIATE`` batches that
  re-check both references per key (a concurrent writer that admits or
  retires the id keeps its key).  Integrity is checked before and after.

Usage::

    python3 scripts/state_db_hygiene.py --hermes-home ~/.hermes          # dry run (all three)
    python3 scripts/state_db_hygiene.py --parity --apply                 # create the tables
    python3 scripts/state_db_hygiene.py --locks --apply                  # unlink orphan locks
    python3 scripts/state_db_hygiene.py --meta-orphans --apply           # delete orphan admission metadata
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hermes_cli.session_store_retention import discover_stores  # sys.path bootstrap above

PARITY_TABLE = "delivery_obligations"
#: The canonical 15-column DDL from ``_ensure_obligations_table`` (fresh-table arm).
PARITY_DDL = (
    "CREATE TABLE IF NOT EXISTS delivery_obligations ("
    "obligation_id TEXT PRIMARY KEY, "
    "session_key TEXT NOT NULL, "
    "platform TEXT NOT NULL, "
    "chat_id TEXT NOT NULL, "
    "thread_id TEXT, "
    "content TEXT NOT NULL, "
    "state TEXT NOT NULL, "
    "attempts INTEGER NOT NULL DEFAULT 0, "
    "created_at REAL NOT NULL, "
    "updated_at REAL NOT NULL, "
    "owner_pid INTEGER, "
    "owner_started_at INTEGER, "
    "last_error TEXT, "
    "adapter_profile TEXT, "
    "routing_metadata TEXT)"
)
#: Live store lock suffixes: never unlinked, whatever their age.  The store
#: lock names are exact (``state.db<suffix>``); a recovery leftover like
#: ``recovered-state.db.quarantine.lock`` is NOT a live store lock.
STORE_LOCK_SUFFIXES = (".auto-maintenance.lock", ".fts_rebuild.lock",
                       ".quarantine.lock", ".repair.lock")
_STORE_LOCK_NAMES = frozenset(f"state.db{suffix}" for suffix in STORE_LOCK_SUFFIXES)
UPDATE_LOCK_NAME = ".hermes-update-in-progress.lock"
MAX_UNLINKS = 100
MIN_LOCK_AGE_DAYS = 14.0
UPDATE_LOCK_MIN_AGE_HOURS = 24.0
RECOVERY_PREFIX = "recovered-state"


# --------------------------------------------------------------------------- shared helpers
def _readonly_conn(db_path: Path) -> sqlite3.Connection:
    """Read-only connection; ``immutable=1`` when no live WAL/journal exists."""
    wal = Path(str(db_path) + "-wal")
    journal = Path(str(db_path) + "-journal")
    try:
        live_wal = wal.is_file() and wal.stat().st_size > 0
    except OSError:
        live_wal = True
    try:
        hot_journal = journal.is_file()
    except OSError:
        hot_journal = True
    suffix = "&immutable=1" if not (live_wal or hot_journal) else ""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro{suffix}", uri=True, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA busy_timeout=15000")
    return conn


def _table_columns(conn: sqlite3.Connection, table: str = PARITY_TABLE) -> list[tuple[str, str]]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return [(str(row[1]), str(row[2])) for row in rows]


def _has_table(conn: sqlite3.Connection, table: str = PARITY_TABLE) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    return row is not None


def live_holders(db_path: Path) -> list[int]:
    """PIDs holding ``state.db``, its ``-wal`` or ``-shm`` open (pure /proc scan)."""
    wanted: set[str] = set()
    for suffix in ("", "-wal", "-shm"):
        try:
            wanted.add(os.path.realpath(str(db_path) + suffix))
        except OSError:
            continue
    me = os.getpid()
    holders: set[int] = set()
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == me:
            continue
        fd_dir = f"/proc/{entry}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(f"{fd_dir}/{fd}")
            except OSError:
                continue
            if target in wanted:
                holders.add(int(entry))
                break
    return sorted(holders)


def _stamp(now: float) -> str:
    return time.strftime("%Y%m%dT%H%M%S", time.localtime(now))


def _iso(now: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now))


# --------------------------------------------------------------------------- schema parity
def _inspect_one(target: Any, reference: list[tuple[str, str]] | None) -> dict[str, Any]:
    entry: dict[str, Any] = {"store": target.name, "path": str(target.db_path),
                             "is_root": bool(target.is_root)}
    try:
        with closing(_readonly_conn(target.db_path)) as conn:
            if not _has_table(conn):
                entry["present"] = False
                entry["columns"] = []
                entry["rows"] = 0
            else:
                entry["present"] = True
                entry["columns"] = [f"{name}:{kind}" for name, kind in _table_columns(conn)]
                entry["rows"] = int(
                    conn.execute(f"SELECT COUNT(*) FROM {PARITY_TABLE}").fetchone()[0]
                )
    except (sqlite3.Error, OSError) as exc:
        entry.update(error=f"{type(exc).__name__}: {exc}", action="error")
        return entry
    if target.is_root:
        entry["action"] = "reference_untouched"
        return entry
    if reference is None:
        entry["action"] = "no_reference"
    elif entry["present"]:
        expected = [f"{name}:{kind}" for name, kind in reference]
        entry["action"] = "parity_ok" if entry["columns"] == expected else "column_mismatch"
    else:
        entry["action"] = "missing_table"
    return entry


def _reference_columns(hermes_home: Path) -> tuple[list[tuple[str, str]] | None, str]:
    """The default store's ``delivery_obligations`` columns, or (None, reason)."""
    root_db = hermes_home / "state.db"
    if not root_db.is_file():
        return None, "default store state.db missing"
    try:
        with closing(_readonly_conn(root_db)) as conn:
            if not _has_table(conn):
                return None, "default store has no delivery_obligations table"
            columns = _table_columns(conn)
    except (sqlite3.Error, OSError) as exc:
        return None, f"default store unreadable: {type(exc).__name__}: {exc}"
    return (columns, "") if columns else (None, "default store table has no columns")


def _integrity_ok(db_path: Path) -> tuple[bool, str]:
    try:
        with closing(_readonly_conn(db_path)) as conn:
            row = conn.execute("PRAGMA integrity_check").fetchone()
            verdict = str(row[0]) if row is not None else "empty"
    except (sqlite3.Error, OSError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return verdict == "ok", verdict


def _sqlite_backup(src_path: Path, dst_path: Path) -> None:
    """Consistent copy of a store (WAL-aware) into ``dst_path``; raises on failure."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.unlink(missing_ok=True)
    with closing(sqlite3.connect(str(src_path), timeout=15.0)) as src:
        with closing(sqlite3.connect(str(dst_path), timeout=15.0)) as dst:
            src.backup(dst)


def _apply_parity_one(target: Any, reference: list[tuple[str, str]],
                      backup_dir: Path) -> dict[str, Any]:
    """Create the missing parity table on ONE profile store (never the default)."""
    entry: dict[str, Any] = {"store": target.name, "path": str(target.db_path)}
    if target.is_root:
        entry.update(action="reference_untouched")
        return entry
    holders = live_holders(target.db_path)
    if holders:
        entry.update(action="skipped_live_holder", holders=holders)
        return entry
    backup = backup_dir / f"{target.name}.state.db"
    try:
        _sqlite_backup(target.db_path, backup)
    except (sqlite3.Error, OSError) as exc:
        entry.update(action="backup_failed", error=f"{type(exc).__name__}: {exc}")
        return entry
    ok, verdict = _integrity_ok(backup)
    entry["backup"] = {"path": str(backup), "integrity_check": verdict}
    if not ok:
        entry.update(action="backup_failed", error="backup integrity_check failed")
        return entry
    try:
        with closing(sqlite3.connect(str(target.db_path), timeout=15.0)) as conn:
            conn.execute("PRAGMA busy_timeout=15000")
            conn.execute("BEGIN IMMEDIATE")
            try:
                if _has_table(conn):
                    conn.execute("ROLLBACK")
                    entry.update(action="already_present")
                    return entry
                conn.execute(PARITY_DDL)
                created = _table_columns(conn)
                rows = int(conn.execute(f"SELECT COUNT(*) FROM {PARITY_TABLE}").fetchone()[0])
                if created != reference:
                    conn.execute("ROLLBACK")
                    entry.update(action="error", error="created columns differ from the reference")
                    return entry
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
    except (sqlite3.Error, OSError) as exc:
        entry.update(action="error", error=f"{type(exc).__name__}: {exc}")
        return entry
    ok, verdict = _integrity_ok(target.db_path)
    entry.update(action="created" if ok else "error", rows=rows, integrity_check=verdict)
    if not ok:
        entry["error"] = "post-migration integrity_check failed"
    return entry


def run_parity(hermes_home: Path, *, apply: bool, now: float) -> dict[str, Any]:
    """Inspect every store; with ``apply`` create the missing table on profile stores."""
    start = time.time()
    targets = discover_stores(hermes_home)
    reference, why = _reference_columns(hermes_home)
    result: dict[str, Any] = {
        "operation": "parity", "table": PARITY_TABLE, "dry_run": not apply,
        "started_at": _iso(start), "reference": None, "stores": [],
    }
    if reference is None:
        result["error"] = why
    else:
        result["reference"] = [f"{name}:{kind}" for name, kind in reference]
    backup_dir = hermes_home / "backups" / f"state-db-hygiene-{_stamp(now)}"
    for target in targets:
        entry = _inspect_one(target, reference)
        if (
            apply and reference is not None and not target.is_root
            and entry.get("action") == "missing_table"
        ):
            entry = _apply_parity_one(target, reference, backup_dir)
        result["stores"].append(entry)
    result["finished_at"] = _iso(time.time())
    result["summary"] = _parity_summary(result["stores"])
    return result


def _parity_summary(stores: list[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in stores:
        action = str(entry.get("action", "unknown"))
        counts[action] = counts.get(action, 0) + 1
    return counts


# --------------------------------------------------------------------------- orphan locks
def _proc_fd_paths() -> set[str]:
    """Every path some live process holds open (``/proc/*/fd`` readlink scan)."""
    paths: set[str] = set()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        fd_dir = f"/proc/{entry}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                paths.add(os.readlink(f"{fd_dir}/{fd}"))
            except OSError:
                continue
    return paths


def _proc_lock_inodes() -> set[int]:
    """Inodes of every lock currently held, from ``/proc/locks``."""
    inodes: set[int] = set()
    try:
        text = Path("/proc/locks").read_text(encoding="utf-8")
    except OSError:
        return inodes
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        try:
            inodes.add(int(parts[5].rsplit(":", 1)[-1]))
        except ValueError:
            continue
    return inodes


def _update_process_alive() -> bool:
    """True when a live process looks like ``hermes update`` (bounded /proc scan)."""
    me = os.getpid()
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == me:
            continue
        try:
            raw = Path(f"/proc/{entry}/cmdline").read_bytes()
        except OSError:
            continue
        args = [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]
        if "update" in args and any("hermes" in arg.lower() for arg in args[:3]):
            return True
    return False


def _recovery_owner(lock_name: str) -> str:
    """``recovered-state.db.fts_rebuild.lock`` -> ``recovered-state.db``."""
    return lock_name.split(".db", 1)[0] + ".db"


def _lock_candidates(hermes_home: Path) -> list[dict[str, Any]]:
    """Only the provably-orphan lock classes; live store locks are never listed.

    A general "<owner>.lock with a missing owner" rule is NOT applied: the lock
    name is not the owner's path (``auth.lock`` guards ``auth.json``,
    ``.checkpoints.lock`` guards a directory, ``.install.lock`` guards an
    install), so that rule would classify live coordination files as orphans.
    """
    candidates: list[dict[str, Any]] = []
    try:
        top = sorted(os.listdir(hermes_home))
    except OSError:
        return candidates
    for name in top:
        path = hermes_home / name
        if not path.is_file() or path.is_symlink():
            continue
        if name.startswith(RECOVERY_PREFIX) and (
            name.endswith(".lock") or name == "recovered-state-partial.db-wal"
        ):
            owner = _recovery_owner(name) if ".db" in name else name
            if not (hermes_home / owner).exists():
                candidates.append({"path": path, "class": "recovery_leftover", "owner": owner})
        elif name == UPDATE_LOCK_NAME:
            candidates.append({"path": path, "class": "update_lock", "owner": "hermes update"})
    return candidates


def run_locks(hermes_home: Path, *, apply: bool, now: float) -> dict[str, Any]:
    """List (and with ``apply`` unlink) provably orphan lock files, capped at 100."""
    start = time.time()
    candidates = _lock_candidates(hermes_home)
    fd_paths = _proc_fd_paths()
    lock_inodes = _proc_lock_inodes()
    update_alive = _update_process_alive() if any(
        c["class"] == "update_lock" for c in candidates
    ) else False
    min_age_s = MIN_LOCK_AGE_DAYS * 86400.0
    entries: list[dict[str, Any]] = []
    unlinked = 0
    for candidate in candidates:
        path: Path = candidate["path"]
        entry: dict[str, Any] = {**candidate, "path": str(path)}
        if path.name in _STORE_LOCK_NAMES:
            entry["decision"] = "skipped_live_store_lock"
            entries.append(entry)
            continue
        try:
            st = path.stat()
        except OSError as exc:
            entry.update(decision="skipped_unreadable", reason=f"{type(exc).__name__}: {exc}")
            entries.append(entry)
            continue
        age_days = max(0.0, (now - st.st_mtime) / 86400.0)
        entry["age_days"] = round(age_days, 1)
        entry["size"] = st.st_size
        if candidate["class"] == "update_lock":
            required = max(min_age_s, UPDATE_LOCK_MIN_AGE_HOURS * 3600.0)
        else:
            required = min_age_s
        if st.st_mtime > now - required:
            entry["decision"] = "skipped_too_young"
        elif candidate["class"] == "update_lock" and update_alive:
            entry["decision"] = "skipped_update_running"
        elif str(path) in fd_paths or os.path.realpath(str(path)) in fd_paths:
            entry["decision"] = "skipped_open_fd"
        elif st.st_ino in lock_inodes:
            entry["decision"] = "skipped_held_lock"
        elif unlinked >= MAX_UNLINKS:
            entry["decision"] = "skipped_cap_reached"
        elif apply:
            try:
                path.unlink()
                entry["decision"] = "unlinked"
                unlinked += 1
            except OSError as exc:
                entry["decision"] = "error"
                entry["error"] = f"{type(exc).__name__}: {exc}"
        else:
            entry["decision"] = "would_unlink"
        entries.append(entry)
    return {
        "operation": "locks", "dry_run": not apply, "started_at": _iso(start),
        "finished_at": _iso(time.time()), "min_age_days": MIN_LOCK_AGE_DAYS,
        "max_unlinks": MAX_UNLINKS, "candidates": entries,
        "summary": _locks_summary(entries),
    }


def _locks_summary(entries: list[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in entries:
        decision = str(entry.get("decision", "unknown"))
        counts[decision] = counts.get(decision, 0) + 1
    return counts


# --------------------------------------------------------------------------- orphan admission metadata
#: ``state_meta`` families keyed by an admission id that die with its admission row / tombstone.
#: Canonical sources: ``RESULT_PREFIX`` / ``STEER_EVIDENCE_PREFIX`` (persistence/sqlite/conversation/
#: _store/terminal.py), ``WAIT_PREFIX`` (persistence/sqlite/authority/_runtime.py), and the retired
#: tombstone ``ADMISSION_PREFIX`` that exact retries still read until it expires.  Duplicated as
#: literals because scripts outside persistence/ may not import persistence.sqlite (backend-imports
#: lint); tests/hermes_cli/test_state_db_hygiene.py asserts they equal the canonical constants.
ADMISSION_META_PREFIXES: tuple[tuple[str, str], ...] = (
    ("gateway.admission.result.v1.", "result"),
    ("gateway.admission.wait.v1.", "wait"),
    ("gateway.steer_evidence.v1.", "steer_evidence"),
)
ADMISSION_TOMBSTONE_PREFIX = "gateway.terminal_admission.v1."
META_BATCH_SIZE = 100
MAX_META_BATCH_SIZE = 1000
META_SAMPLE_KEYS = 20
_META_ORPHAN_SQL = (
    "SELECT m.key, COALESCE(LENGTH(m.value), 0) FROM state_meta AS m"
    " WHERE m.key GLOB ?"
    " AND NOT EXISTS (SELECT 1 FROM session_admissions AS a WHERE a.admission_id = substr(m.key, ?))"
    " AND NOT EXISTS (SELECT 1 FROM state_meta AS t WHERE t.key = ? || substr(m.key, ?))"
    " ORDER BY m.key"
)
_META_FAILURE_PREFIXES = ("aborted_",)


def _meta_shape(conn: sqlite3.Connection) -> str | None:
    """The skip action when the store lacks the tables an orphan verdict reads; None when usable."""
    if not _has_table(conn, "state_meta"):
        return "skipped_no_state_meta"
    if not _has_table(conn, "session_admissions"):
        return "skipped_no_admission_table"
    return None


def _inspect_meta(conn: sqlite3.Connection) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Admission-metadata census and the orphan candidates of one open connection (read only).

    An orphan is a family key whose admission id neither a ``session_admissions`` row names nor a
    ``gateway.terminal_admission.v1.<id>`` tombstone keeps alive: no admission, retry or retirement
    path can read it again.  A terminal admission whose row still exists and a retired admission
    whose tombstone is still inside the retry horizon are referenced and never reported.
    """
    stats: dict[str, Any] = {
        "state_meta_rows": int(conn.execute("SELECT COUNT(*) FROM state_meta").fetchone()[0]),
        "families": {},
        "orphan_keys": 0,
        "orphan_bytes": 0,
        "orphan_sample": [],
    }
    candidates: list[dict[str, Any]] = []
    for prefix, family in ADMISSION_META_PREFIXES:
        keys, size = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(LENGTH(value)), 0) FROM state_meta WHERE key GLOB ?",
            (prefix + "*",),
        ).fetchone()
        orphans: list[dict[str, Any]] = [
            {"key": str(key), "family": family, "admission_id": str(key)[len(prefix):], "bytes": int(length)}
            for key, length in conn.execute(
                _META_ORPHAN_SQL, (prefix + "*", len(prefix) + 1, ADMISSION_TOMBSTONE_PREFIX, len(prefix) + 1)
            )
        ]
        orphan_bytes = sum(candidate["bytes"] for candidate in orphans)
        stats["families"][family] = {
            "keys": int(keys),
            "bytes": int(size),
            "orphans": len(orphans),
            "orphan_bytes": orphan_bytes,
        }
        stats["orphan_keys"] += len(orphans)
        stats["orphan_bytes"] += orphan_bytes
        candidates.extend(orphans)
    stats["orphan_sample"] = [candidate["key"] for candidate in candidates[:META_SAMPLE_KEYS]]
    return stats, candidates


def _scan_meta_one(target: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"store": target.name, "path": str(target.db_path), "is_root": bool(target.is_root)}
    try:
        with closing(_readonly_conn(target.db_path)) as conn:
            shape = _meta_shape(conn)
            if shape:
                entry["action"] = shape
                return entry
            stats, _ = _inspect_meta(conn)
    except (sqlite3.Error, OSError) as exc:
        entry.update(action="error", error=f"{type(exc).__name__}: {exc}")
        return entry
    entry.update(stats)
    entry["action"] = "would_delete" if stats["orphan_keys"] else "no_orphans"
    return entry


def _delete_orphan_batches(
    db_path: Path, candidates: list[dict[str, Any]], batch_size: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int]]:
    """Delete *candidates* in bounded transactional batches, re-checking both references per key."""
    deleted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    batch_sizes: list[int] = []
    with closing(sqlite3.connect(str(db_path), timeout=15.0)) as conn:
        conn.execute("PRAGMA busy_timeout=15000")
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start:start + batch_size]
            batch_sizes.append(len(batch))
            conn.execute("BEGIN IMMEDIATE")
            try:
                for candidate in batch:
                    admission_id = candidate["admission_id"]
                    referenced = conn.execute(
                        "SELECT 1 FROM session_admissions WHERE admission_id=?", (admission_id,)
                    ).fetchone() is not None or conn.execute(
                        "SELECT 1 FROM state_meta WHERE key=?", (ADMISSION_TOMBSTONE_PREFIX + admission_id,)
                    ).fetchone() is not None
                    if referenced:
                        skipped.append(candidate)
                        continue
                    if conn.execute("DELETE FROM state_meta WHERE key=?", (candidate["key"],)).rowcount:
                        deleted.append(candidate)
                    else:
                        skipped.append(candidate)
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
    return deleted, skipped, batch_sizes


def _apply_meta_one(target: Any, backup_dir: Path, *, batch_size: int) -> dict[str, Any]:
    """Apply orphan admission-metadata cleanup to ONE store behind backup and integrity gates."""
    entry: dict[str, Any] = {"store": target.name, "path": str(target.db_path), "is_root": bool(target.is_root)}
    try:
        with closing(_readonly_conn(target.db_path)) as conn:
            shape = _meta_shape(conn)
            if shape:
                entry["action"] = shape
                return entry
            stats, _ = _inspect_meta(conn)
    except (sqlite3.Error, OSError) as exc:
        entry.update(action="error", error=f"{type(exc).__name__}: {exc}")
        return entry
    entry.update(stats)
    if stats["orphan_keys"] == 0:
        entry["action"] = "no_orphans"
        return entry
    integrity_ok, verdict = _integrity_ok(target.db_path)
    entry["integrity_before"] = verdict
    if not integrity_ok:
        entry.update(action="aborted_integrity_before", error="integrity_check failed before apply")
        return entry
    backup = backup_dir / f"{target.name}.state.db.meta-orphans"
    try:
        _sqlite_backup(target.db_path, backup)
    except (sqlite3.Error, OSError) as exc:
        entry.update(action="aborted_backup_failed", error=f"{type(exc).__name__}: {exc}")
        return entry
    backup_ok, backup_verdict = _integrity_ok(backup)
    entry["backup"] = {"path": str(backup), "integrity_check": backup_verdict}
    if not backup_ok:
        entry.update(action="aborted_backup_integrity_failed", error="backup integrity_check failed")
        return entry
    try:
        with closing(_readonly_conn(backup)) as conn:
            backup_stats, candidates = _inspect_meta(conn)
        entry["orphans_in_backup"] = backup_stats["orphan_keys"]
        entry["orphan_bytes_in_backup"] = backup_stats["orphan_bytes"]
        if not candidates:
            entry["action"] = "no_orphans"
            return entry
        deleted, skipped, batch_sizes = _delete_orphan_batches(target.db_path, candidates, batch_size)
    except (sqlite3.Error, OSError) as exc:
        entry.update(action="error", error=f"{type(exc).__name__}: {exc}")
        return entry
    ok_after, verdict_after = _integrity_ok(target.db_path)
    entry.update(
        integrity_after=verdict_after,
        deleted=len(deleted),
        deleted_bytes=sum(candidate["bytes"] for candidate in deleted),
        skipped_referenced=len(skipped),
        batch_sizes=batch_sizes,
    )
    if not ok_after:
        entry.update(action="integrity_failed_after", error="integrity_check failed after deletes")
        return entry
    entry["action"] = "deleted"
    return entry


def _meta_summary(entries: list[Mapping[str, Any]]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for entry in entries:
        action = str(entry.get("action", "unknown"))
        summary[action] = summary.get(action, 0) + 1
    for field in ("orphan_keys", "orphan_bytes", "deleted", "deleted_bytes"):
        summary[f"total_{field}"] = sum(int(entry.get(field, 0) or 0) for entry in entries)
    return summary


def _meta_failed(entries: list[Mapping[str, Any]]) -> bool:
    for entry in entries:
        action = str(entry.get("action", ""))
        if action == "error" or action.startswith(_META_FAILURE_PREFIXES) or action == "integrity_failed_after":
            return True
    return False


def run_meta_orphans(
    hermes_home: Path, *, apply: bool, now: float, batch_size: int = META_BATCH_SIZE
) -> dict[str, Any]:
    """Scan every discovered store for orphan admission metadata; with ``apply`` delete them behind gates."""
    start = time.time()
    if batch_size < 1 or batch_size > MAX_META_BATCH_SIZE:
        raise ValueError(f"batch_size must be in 1..{MAX_META_BATCH_SIZE}")
    backup_dir = hermes_home / "backups" / f"state-db-hygiene-{_stamp(now)}"
    result: dict[str, Any] = {
        "operation": "meta_orphans", "dry_run": not apply, "started_at": _iso(start),
        "batch_size": batch_size, "stores": [],
    }
    for target in discover_stores(hermes_home):
        entry = (
            _apply_meta_one(target, backup_dir, batch_size=batch_size)
            if apply else _scan_meta_one(target)
        )
        result["stores"].append(entry)
    result["finished_at"] = _iso(time.time())
    result["summary"] = _meta_summary(result["stores"])
    return result


# --------------------------------------------------------------------------- CLI
def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hermes-home", type=Path, default=None,
                        help="Hermes home to scan (default: ~/.hermes)")
    parser.add_argument("--parity", action="store_true", help="only the schema-parity report/migration")
    parser.add_argument("--locks", action="store_true", help="only the orphan-lock report/cleanup")
    parser.add_argument("--meta-orphans", action="store_true",
                        help="only the orphan admission-metadata report/cleanup")
    parser.add_argument("--batch-size", type=int, default=META_BATCH_SIZE,
                        help=f"orphan-metadata delete batch size (1..{MAX_META_BATCH_SIZE}; "
                             f"default {META_BATCH_SIZE})")
    parser.add_argument("--apply", action="store_true", help="mutate (default is a dry run)")
    parser.add_argument("--receipt", type=Path, default=None, help="receipt JSON path")
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= MAX_META_BATCH_SIZE:
        parser.error(f"--batch-size must be in 1..{MAX_META_BATCH_SIZE}")
    return args


def _home(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser()
    from hermes_constants import get_real_home

    return Path(get_real_home()) / ".hermes"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    home = _home(args.hermes_home)
    if not home.is_dir():
        print(f"no Hermes home at {home}", file=sys.stderr)
        return 2
    now = time.time()
    both = not (args.parity or args.locks or args.meta_orphans)
    receipt: dict[str, Any] = {"tool": "state-db-hygiene", "hermes_home": str(home),
                               "at": _iso(now), "dry_run": not args.apply}
    if args.parity or both:
        receipt["parity"] = run_parity(home, apply=args.apply, now=now)
    if args.locks or both:
        receipt["locks"] = run_locks(home, apply=args.apply, now=now)
    if args.meta_orphans or both:
        receipt["meta_orphans"] = run_meta_orphans(
            home, apply=args.apply, now=now, batch_size=args.batch_size)
    receipt_path = args.receipt or (
        home / "state" / "retention" / f"state-db-hygiene-{_stamp(now)}{'' if args.apply else '.dryrun'}.json"
    )
    receipt["receipt_path"] = str(receipt_path)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    failed = any(
        entry.get("action") == "error"
        for entry in receipt.get("parity", {}).get("stores", [])
    ) or any(
        entry.get("decision") == "error" for entry in receipt.get("locks", {}).get("candidates", [])
    ) or _meta_failed(receipt.get("meta_orphans", {}).get("stores", []))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
