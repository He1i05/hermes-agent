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
    assert payload["meta_orphans"]["dry_run"] is True
    assert receipt.exists() and json.loads(receipt.read_text())["dry_run"] is True
    assert _sha(profile_db) == before


# --------------------------------------------------------------------------- orphan admission metadata
META_RESULT = "gateway.admission.result.v1."
META_WAIT = "gateway.admission.wait.v1."
META_STEER = "gateway.steer_evidence.v1."
META_TOMBSTONE = "gateway.terminal_admission.v1."


def _state_meta_keys(db_path: Path) -> set[str]:
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        return {str(row[0]) for row in conn.execute("SELECT key FROM state_meta")}


def _seed_admission_meta(db_path: Path, *, extra_orphans: int = 0) -> tuple[list[str], int]:
    """Seed one live, one tombstoned and three orphan admission-metadata keys (+ extras).

    Returns ``(orphan_keys, orphan_bytes)`` for the keys no admission row or tombstone references.
    """
    values = {
        META_RESULT + "live-1": '{"result":{"final_response":"kept"},"pad":"' + "L" * 200 + '"}',
        META_RESULT + "retired-1": '{"result":{"final_response":"tomb"},"pad":"' + "R" * 100 + '"}',
        META_TOMBSTONE + "retired-1": '{"admission_id":"retired-1"}',
        META_RESULT + "orphan-1": '{"result":{"final_response":"dead"},"pad":"' + "A" * 300 + '"}',
        META_WAIT + "orphan-2": '{"wait":true,"pad":"' + "B" * 40 + '"}',
        META_STEER + "orphan-3": '{"steer":true,"pad":"' + "C" * 40 + '"}',
        "last_auto_prune": "1700000000",
        "gateway.admission.result_compaction.v1": '{"marks":[]}',
    }
    for index in range(extra_orphans):
        values[f"{META_RESULT}extra-orphan-{index}"] = '{"pad":"' + "E" * 50 + '"}'
    referenced = {META_RESULT + "live-1", META_RESULT + "retired-1"}
    orphan_keys = [key for key in values
                   if key.startswith((META_RESULT, META_WAIT, META_STEER)) and key not in referenced]
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO session_admissions (admission_id, request_id, principal_id, target_session_id,"
            " lineage_json, payload_json, payload_digest, intent, status, outcome)"
            " VALUES ('live-1', 'req-live', 'api', 'sess-1', '[]', '{}', 'digest', 'queue',"
            " 'terminal', 'completed')"
        )
        conn.executemany("INSERT INTO state_meta(key, value) VALUES (?, ?)", list(values.items()))
        conn.commit()
    finally:
        conn.close()
    return orphan_keys, sum(len(values[key]) for key in orphan_keys)


def test_meta_prefixes_match_the_canonical_admission_state_keys():
    from persistence.sqlite.authority._runtime import WAIT_PREFIX
    from persistence.sqlite.conversation._store.terminal import (
        ADMISSION_PREFIX, RESULT_PREFIX, STEER_EVIDENCE_PREFIX,
    )

    hygiene = _load_module()
    assert hygiene.ADMISSION_META_PREFIXES == (
        (RESULT_PREFIX, "result"), (WAIT_PREFIX, "wait"), (STEER_EVIDENCE_PREFIX, "steer_evidence"),
    )
    assert hygiene.ADMISSION_TOMBSTONE_PREFIX == ADMISSION_PREFIX


def test_meta_orphans_dry_run_reports_orphans_and_changes_nothing(home: Path):
    hygiene = _load_module()
    root_db = home / "state.db"
    profile_db = home / "profiles" / "builder" / "state.db"
    orphan_keys, orphan_bytes = _seed_admission_meta(root_db)
    _seed_admission_meta(profile_db, extra_orphans=2)
    root_sha, profile_sha = _sha(root_db), _sha(profile_db)

    report = hygiene.run_meta_orphans(home, apply=False, now=time.time())
    by_store = {entry["store"]: entry for entry in report["stores"]}
    assert report["dry_run"] is True
    default = by_store["default"]
    assert default["action"] == "would_delete"
    assert default["orphan_keys"] == len(orphan_keys) == 3
    assert default["orphan_bytes"] == orphan_bytes
    assert default["families"]["result"]["orphans"] == 1
    assert default["families"]["wait"]["orphans"] == 1
    assert default["families"]["steer_evidence"]["orphans"] == 1
    assert set(default["orphan_sample"]) == set(orphan_keys)
    assert META_RESULT + "live-1" not in default["orphan_sample"]
    assert META_RESULT + "retired-1" not in default["orphan_sample"]
    assert by_store["builder"]["orphan_keys"] == 5
    assert report["summary"]["total_orphan_keys"] == 8
    assert report["summary"]["would_delete"] == 2
    assert _sha(root_db) == root_sha and _sha(profile_db) == profile_sha
    assert not (home / "backups").exists()


def test_meta_orphans_apply_deletes_only_orphans_after_a_verified_backup(home: Path):
    hygiene = _load_module()
    root_db = home / "state.db"
    profile_db = home / "profiles" / "builder" / "state.db"
    orphan_keys, orphan_bytes = _seed_admission_meta(root_db)
    _seed_admission_meta(profile_db)

    report = hygiene.run_meta_orphans(home, apply=True, now=time.time())
    by_store = {entry["store"]: entry for entry in report["stores"]}
    for name, db_path in (("default", root_db), ("builder", profile_db)):
        entry = by_store[name]
        assert entry["action"] == "deleted"
        assert entry["deleted"] == 3
        assert entry["deleted_bytes"] == orphan_bytes
        assert entry["skipped_referenced"] == 0
        assert entry["integrity_before"] == "ok"
        assert entry["integrity_after"] == "ok"
        backup = Path(entry["backup"]["path"])
        assert backup.is_file() and backup.parent.name.startswith("state-db-hygiene-")
        assert entry["backup"]["integrity_check"] == "ok"
        assert entry["orphans_in_backup"] == 3
        # The verified backup is the pre-delete snapshot: it still holds every deleted key.
        assert set(orphan_keys) <= _state_meta_keys(backup)
        keys = _state_meta_keys(db_path)
        assert not (set(orphan_keys) & keys)
        assert {META_RESULT + "live-1", META_RESULT + "retired-1", META_TOMBSTONE + "retired-1",
                "last_auto_prune", "gateway.admission.result_compaction.v1"} <= keys

    again = hygiene.run_meta_orphans(home, apply=True, now=time.time() + 5)
    assert {entry["action"] for entry in again["stores"]} == {"no_orphans"}


def test_meta_orphans_apply_aborts_when_the_backup_fails(home: Path, monkeypatch):
    hygiene = _load_module()
    root_db = home / "state.db"
    profile_db = home / "profiles" / "builder" / "state.db"
    orphan_keys, _ = _seed_admission_meta(root_db)
    _seed_admission_meta(profile_db)

    def boom(_src, _dst):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(hygiene, "_sqlite_backup", boom)
    report = hygiene.run_meta_orphans(home, apply=True, now=time.time())
    for entry in report["stores"]:
        assert entry["action"] == "aborted_backup_failed"
        assert "disk I/O error" in entry["error"]
        assert entry["orphan_keys"] == 3
    assert set(orphan_keys) <= _state_meta_keys(root_db)


def test_meta_orphans_apply_aborts_on_a_failed_integrity_check(home: Path, monkeypatch):
    hygiene = _load_module()
    root_db = home / "state.db"
    orphan_keys, _ = _seed_admission_meta(root_db)
    monkeypatch.setattr(hygiene, "_integrity_ok", lambda _path: (False, "corrupt"))

    report = hygiene.run_meta_orphans(home, apply=True, now=time.time())
    entry = {entry["store"]: entry for entry in report["stores"]}["default"]
    assert entry["action"] == "aborted_integrity_before"
    assert entry["integrity_before"] == "corrupt"
    assert entry["orphan_keys"] == 3
    assert not (home / "backups").exists()
    assert set(orphan_keys) <= _state_meta_keys(root_db)


def test_meta_orphans_apply_aborts_when_the_backup_integrity_check_fails(home: Path, monkeypatch):
    hygiene = _load_module()
    root_db = home / "state.db"
    orphan_keys, _ = _seed_admission_meta(root_db)
    real = hygiene._integrity_ok

    def fake(path):
        if "backups" in str(path):
            return False, "backup corrupt"
        return real(path)

    monkeypatch.setattr(hygiene, "_integrity_ok", fake)
    report = hygiene.run_meta_orphans(home, apply=True, now=time.time())
    entry = {entry["store"]: entry for entry in report["stores"]}["default"]
    assert entry["action"] == "aborted_backup_integrity_failed"
    assert entry["integrity_before"] == "ok"
    assert entry["backup"]["integrity_check"] == "backup corrupt"
    assert set(orphan_keys) <= _state_meta_keys(root_db)


def test_meta_orphans_apply_deletes_in_bounded_batches(tmp_path: Path):
    hygiene = _load_module()
    home = tmp_path / "hermes"
    root_db = _build_store(home, with_obligations=False)
    orphan_keys, _ = _seed_admission_meta(root_db, extra_orphans=5)

    report = hygiene.run_meta_orphans(home, apply=True, now=time.time(), batch_size=3)
    entry = report["stores"][0]
    assert entry["deleted"] == 8
    assert entry["batch_sizes"] == [3, 3, 2]
    keys = _state_meta_keys(root_db)
    assert not (set(orphan_keys) & keys)
    assert {META_RESULT + "live-1", META_TOMBSTONE + "retired-1"} <= keys


def test_meta_orphans_skips_stores_without_the_reference_tables(tmp_path: Path):
    hygiene = _load_module()
    home = tmp_path / "hermes"
    home.mkdir()
    root_db = home / "state.db"
    conn = sqlite3.connect(root_db)
    conn.execute("CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute("INSERT INTO state_meta VALUES (?, ?)", (META_RESULT + "orphan-1", '{"x":1}'))
    conn.commit()
    conn.close()
    profile_dir = home / "profiles" / "ghost"
    profile_dir.mkdir(parents=True)
    ghost_db = profile_dir / "state.db"
    conn = sqlite3.connect(ghost_db)
    conn.execute("CREATE TABLE session_admissions (admission_id TEXT PRIMARY KEY)")
    conn.commit()
    conn.close()

    report = hygiene.run_meta_orphans(home, apply=True, now=time.time())
    by_store = {entry["store"]: entry for entry in report["stores"]}
    assert by_store["default"]["action"] == "skipped_no_admission_table"
    assert by_store["ghost"]["action"] == "skipped_no_state_meta"
    assert _state_meta_keys(root_db) == {META_RESULT + "orphan-1"}
    assert not (home / "backups").exists()


def test_cli_meta_orphans_is_dry_run_by_default_and_apply_deletes(
    home: Path, tmp_path: Path, capsys,
):
    hygiene = _load_module()
    root_db = home / "state.db"
    profile_db = home / "profiles" / "builder" / "state.db"
    orphan_keys, _ = _seed_admission_meta(root_db)
    _seed_admission_meta(profile_db)
    root_sha, profile_sha = _sha(root_db), _sha(profile_db)

    dry_receipt = tmp_path / "meta-dry.json"
    rc = hygiene.main(["--hermes-home", str(home), "--meta-orphans", "--receipt", str(dry_receipt)])
    assert rc == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["dry_run"] is True and dry["meta_orphans"]["dry_run"] is True
    assert "parity" not in dry and "locks" not in dry
    assert dry["meta_orphans"]["summary"]["would_delete"] == 2
    assert json.loads(dry_receipt.read_text())["meta_orphans"]["dry_run"] is True
    assert _sha(root_db) == root_sha and _sha(profile_db) == profile_sha

    apply_receipt = tmp_path / "meta-apply.json"
    rc = hygiene.main(["--hermes-home", str(home), "--meta-orphans", "--apply",
                       "--batch-size", "2", "--receipt", str(apply_receipt)])
    assert rc == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["dry_run"] is False
    assert applied["meta_orphans"]["summary"]["total_deleted"] == 6
    assert not (set(orphan_keys) & _state_meta_keys(root_db))
    assert json.loads(apply_receipt.read_text())["meta_orphans"]["dry_run"] is False


def test_cli_meta_orphans_exits_nonzero_when_a_store_aborts(home: Path, tmp_path: Path, capsys, monkeypatch):
    hygiene = _load_module()
    _seed_admission_meta(home / "state.db")

    def boom(_src, _dst):
        raise sqlite3.OperationalError("boom")

    monkeypatch.setattr(hygiene, "_sqlite_backup", boom)
    rc = hygiene.main(["--hermes-home", str(home), "--meta-orphans", "--apply",
                       "--receipt", str(tmp_path / "meta-fail.json")])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    actions = {entry["store"]: entry["action"] for entry in payload["meta_orphans"]["stores"]}
    assert actions["default"] == "aborted_backup_failed"
    assert actions["builder"] == "no_orphans"


def test_cli_rejects_an_out_of_range_meta_batch_size(home: Path):
    hygiene = _load_module()
    with pytest.raises(SystemExit):
        hygiene.main(["--hermes-home", str(home), "--meta-orphans", "--batch-size", "0"])
