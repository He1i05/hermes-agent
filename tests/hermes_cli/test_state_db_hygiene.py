"""Offline state.db hygiene: delivery_obligations parity and orphan lock cleanup.

Card t_f1c60e21 (design §3, §7) — both operations are dry-run by default,
bounded, idempotent and refuse to touch a live store's lock file.  Fixtures are
synthetic ``state.db`` stores in ``tmp_path``; no live Hermes home is read.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

from persistence_assembly import open_persistence, profile_scope

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "state_db_hygiene.py"

OBLIGATIONS_DDL = (
    "CREATE TABLE delivery_obligations ("
    "obligation_id TEXT PRIMARY KEY, session_key TEXT NOT NULL, platform TEXT NOT NULL, "
    "chat_id TEXT NOT NULL, thread_id TEXT, content TEXT NOT NULL, state TEXT NOT NULL, "
    "attempts INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, updated_at REAL NOT NULL, "
    "owner_pid INTEGER, owner_started_at INTEGER, last_error TEXT, adapter_profile TEXT, "
    "routing_metadata TEXT)"
)
EXPECTED_COLUMNS = [
    ("obligation_id", "TEXT"), ("session_key", "TEXT"), ("platform", "TEXT"),
    ("chat_id", "TEXT"), ("thread_id", "TEXT"), ("content", "TEXT"), ("state", "TEXT"),
    ("attempts", "INTEGER"), ("created_at", "REAL"), ("updated_at", "REAL"),
    ("owner_pid", "INTEGER"), ("owner_started_at", "INTEGER"), ("last_error", "TEXT"),
    ("adapter_profile", "TEXT"), ("routing_metadata", "TEXT"),
]
DAY = 86400.0


def _load_module():
    spec = importlib.util.spec_from_file_location("state_db_hygiene_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_store(home: Path, *, with_obligations: bool = False) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    with open_persistence(profile_scope(home=home), eager=True):
        pass
    db_path = home / "state.db"
    if with_obligations:
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(OBLIGATIONS_DDL)
            conn.commit()
        finally:
            conn.close()
    return db_path


def _columns(db_path: Path) -> list[tuple[str, str]]:
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        return [(str(row[1]), str(row[2]))
                for row in conn.execute("PRAGMA table_info(delivery_obligations)")]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    root = tmp_path / "hermes"
    _build_store(root, with_obligations=True)
    _build_store(root / "profiles" / "builder", with_obligations=False)
    return root


# --------------------------------------------------------------------------- parity


def test_parity_dry_run_reports_only_and_changes_nothing(home: Path, tmp_path: Path):
    hygiene = _load_module()
    profile_db = home / "profiles" / "builder" / "state.db"
    before = _sha(profile_db)
    report = hygiene.run_parity(home, apply=False, now=time.time())
    by_store = {entry["store"]: entry for entry in report["stores"]}
    assert by_store["default"]["action"] == "reference_untouched"
    assert by_store["builder"]["action"] == "missing_table"
    assert by_store["builder"]["present"] is False
    assert report["reference"] == [f"{name}:{kind}" for name, kind in EXPECTED_COLUMNS]
    assert report["dry_run"] is True
    assert _sha(profile_db) == before
    assert not (home / "backups").exists()


def test_parity_apply_creates_the_table_with_backup_and_is_idempotent(
    home: Path, tmp_path: Path,
):
    hygiene = _load_module()
    root_db = home / "state.db"
    profile_db = home / "profiles" / "builder" / "state.db"
    root_before = _sha(root_db)

    first = hygiene.run_parity(home, apply=True, now=time.time())
    by_store = {entry["store"]: entry for entry in first["stores"]}
    assert by_store["builder"]["action"] == "created"
    assert by_store["builder"]["rows"] == 0
    assert by_store["builder"]["integrity_check"] == "ok"
    backup = Path(by_store["builder"]["backup"]["path"])
    assert backup.is_file() and backup.parent.name.startswith("state-db-hygiene-")
    assert _columns(profile_db) == EXPECTED_COLUMNS
    # The default store is never modified.
    assert _sha(root_db) == root_before
    assert by_store["default"]["action"] == "reference_untouched"

    second = hygiene.run_parity(home, apply=True, now=time.time())
    again = {entry["store"]: entry for entry in second["stores"]}
    assert again["builder"]["action"] == "parity_ok"
    assert _sha(root_db) == root_before


def test_parity_apply_refuses_a_live_holder(home: Path, tmp_path: Path, monkeypatch):
    hygiene = _load_module()
    profile_db = home / "profiles" / "builder" / "state.db"
    before = _sha(profile_db)
    monkeypatch.setattr(hygiene, "live_holders", lambda _db: [4242])
    report = hygiene.run_parity(home, apply=True, now=time.time())
    by_store = {entry["store"]: entry for entry in report["stores"]}
    assert by_store["builder"]["action"] == "skipped_live_holder"
    assert by_store["builder"]["holders"] == [4242]
    assert _sha(profile_db) == before


def test_parity_column_mismatch_is_reported_and_never_altered(
    home: Path, tmp_path: Path,
):
    hygiene = _load_module()
    other = home / "profiles" / "scout"
    db_path = _build_store(other, with_obligations=False)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE delivery_obligations (obligation_id TEXT PRIMARY KEY, extra TEXT)")
        conn.commit()
    finally:
        conn.close()
    before = _sha(db_path)
    report = hygiene.run_parity(home, apply=True, now=time.time())
    by_store = {entry["store"]: entry for entry in report["stores"]}
    assert by_store["scout"]["action"] == "column_mismatch"
    assert _sha(db_path) == before


def test_parity_reports_no_reference_when_the_default_store_lacks_the_table(tmp_path: Path):
    hygiene = _load_module()
    root = tmp_path / "hermes"
    _build_store(root, with_obligations=False)
    _build_store(root / "profiles" / "builder", with_obligations=False)
    report = hygiene.run_parity(root, apply=True, now=time.time())
    assert report["error"]
    assert {entry["action"] for entry in report["stores"]} == {"reference_untouched", "no_reference"}


# --------------------------------------------------------------------------- orphan locks


def _age(path: Path, days: float) -> None:
    when = time.time() - days * DAY
    os.utime(path, (when, when))


def _lock(home: Path, name: str, *, age_days: float = 30.0) -> Path:
    path = home / name
    path.write_bytes(b"")
    _age(path, age_days)
    return path


def test_locks_dry_run_lists_only_orphan_classes_and_apply_unlinks_them(tmp_path: Path):
    hygiene = _load_module()
    home = tmp_path / "hermes"
    home.mkdir()
    orphan = _lock(home, "recovered-state.db.fts_rebuild.lock")
    orphan_partial = _lock(home, "recovered-state-partial.db.quarantine.lock")
    orphan_wal = _lock(home, "recovered-state-partial.db-wal")
    update_lock = _lock(home, ".hermes-update-in-progress.lock")
    live_store_lock = _lock(home, "state.db.auto-maintenance.lock")
    young = _lock(home, "recovered-state.db.repair.lock", age_days=2.0)
    # A leftover whose data file still exists is not an orphan.
    (home / "recovered-state-extra.db").write_text("present", encoding="utf-8")
    kept = _lock(home, "recovered-state-extra.db.old-quarantine.lock")

    dry = hygiene.run_locks(home, apply=False, now=time.time())
    decisions = {Path(entry["path"]).name: entry["decision"] for entry in dry["candidates"]}
    unlinkable = {name for name, decision in decisions.items() if decision == "would_unlink"}
    assert unlinkable == {
        "recovered-state.db.fts_rebuild.lock",
        "recovered-state-partial.db.quarantine.lock",
        "recovered-state-partial.db-wal",
        ".hermes-update-in-progress.lock",
    }
    assert decisions["recovered-state.db.repair.lock"] == "skipped_too_young"
    assert "state.db.auto-maintenance.lock" not in decisions
    assert "recovered-state-extra.db.old-quarantine.lock" not in decisions
    for path in (orphan, orphan_partial, orphan_wal, update_lock, live_store_lock, young, kept):
        assert path.exists()

    applied = hygiene.run_locks(home, apply=True, now=time.time())
    decisions = {Path(entry["path"]).name: entry["decision"] for entry in applied["candidates"]}
    assert decisions["recovered-state.db.fts_rebuild.lock"] == "unlinked"
    assert decisions["recovered-state-partial.db.quarantine.lock"] == "unlinked"
    assert decisions["recovered-state-partial.db-wal"] == "unlinked"
    assert decisions[".hermes-update-in-progress.lock"] == "unlinked"
    for path in (orphan, orphan_partial, orphan_wal, update_lock):
        assert not path.exists()
    # Live owners keep their locks: the store lock, the existing owner's
    # leftover, and a too-young orphan.
    assert live_store_lock.exists()
    assert kept.exists()
    assert young.exists()


def test_locks_never_report_a_live_store_lock_even_when_old(tmp_path: Path):
    hygiene = _load_module()
    home = tmp_path / "hermes"
    home.mkdir()
    for suffix in (".auto-maintenance.lock", ".fts_rebuild.lock",
                   ".quarantine.lock", ".repair.lock"):
        _lock(home, f"state.db{suffix}", age_days=400.0)
    report = hygiene.run_locks(home, apply=True, now=time.time())
    assert report["candidates"] == []
    for suffix in (".auto-maintenance.lock", ".fts_rebuild.lock",
                   ".quarantine.lock", ".repair.lock"):
        assert (home / f"state.db{suffix}").exists()


def test_locks_skip_a_file_with_an_open_fd_and_a_fresh_update_lock(tmp_path: Path):
    hygiene = _load_module()
    home = tmp_path / "hermes"
    home.mkdir()
    opened = _lock(home, "recovered-state.db.quarantine.lock")
    fresh_update = _lock(home, ".hermes-update-in-progress.lock", age_days=0.05)
    fd = os.open(opened, os.O_RDWR)
    try:
        report = hygiene.run_locks(home, apply=True, now=time.time())
    finally:
        os.close(fd)
    decisions = {Path(entry["path"]).name: entry["decision"] for entry in report["candidates"]}
    assert decisions["recovered-state.db.quarantine.lock"] == "skipped_open_fd"
    assert decisions[".hermes-update-in-progress.lock"] == "skipped_too_young"
    assert opened.exists() and fresh_update.exists()


def test_locks_skip_a_file_whose_inode_is_in_proc_locks(tmp_path: Path, monkeypatch):
    """A held flock (inode listed in /proc/locks) is never unlinked."""
    hygiene = _load_module()
    home = tmp_path / "hermes"
    home.mkdir()
    held = _lock(home, "recovered-state.db.quarantine.lock")
    fd = os.open(held, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # /proc/*/fd sees our own open fd too; hide it so the /proc/locks arm runs.
        monkeypatch.setattr(hygiene, "_proc_fd_paths", lambda: set())
        report = hygiene.run_locks(home, apply=True, now=time.time())
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    decisions = {Path(entry["path"]).name: entry["decision"] for entry in report["candidates"]}
    assert decisions["recovered-state.db.quarantine.lock"] == "skipped_held_lock"
    assert held.exists()


def test_cli_defaults_to_dry_run_and_writes_a_receipt(home: Path, tmp_path: Path, capsys):
    hygiene = _load_module()
    profile_db = home / "profiles" / "builder" / "state.db"
    before = _sha(profile_db)
    receipt = tmp_path / "receipt.json"
    rc = hygiene.main(["--hermes-home", str(home), "--receipt", str(receipt)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["parity"]["dry_run"] is True
    assert payload["locks"]["dry_run"] is True
    assert receipt.exists() and json.loads(receipt.read_text())["dry_run"] is True
    assert _sha(profile_db) == before
