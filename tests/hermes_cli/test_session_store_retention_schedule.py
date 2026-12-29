"""Scheduling contract for the bounded session-store retention pruner (Option C).

The pruner is meant to ride a recurring maintenance job, so the properties that
make that safe are pinned here:

* the default invocation is a dry run that deletes nothing;
* ``--if-enabled`` makes ``retention.sessions.enabled`` the single live switch
  (a disabled policy downgrades ``--apply`` to a dry run and exits 0, instead of
  failing the scheduled job every night);
* the kill switch short-circuits every store before any store is opened;
* a missing/short-circuited root-store backup yields ``skipped_backup_gate``
  with zero deletes while the other stores still run;
* every run leaves a greppable ``session-retention ...`` summary line plus the
  JSON receipt it names.

Every fixture is a synthetic ``state.db`` under ``tmp_path``; no live Hermes
store is opened and nothing outside the temp home is written.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli.session_store_retention import (
    SessionStorePolicy,
    StoreBackupGatePolicy,
    receipt_summary_line,
    root_backup_gate,
    run_session_store_retention,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "session_store_retention.py"
KILL_SWITCH = "HERMES_RETENTION_SESSIONS_DISABLED"
CEILING = 200 * 1024


def _make_store(db: Path, sessions: list[dict]) -> None:
    """Create a minimal but pruner-compatible state.db with a message payload."""
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            started_at REAL NOT NULL,
            ended_at REAL,
            last_activity_at REAL,
            pinned INTEGER NOT NULL DEFAULT 0,
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT,
            timestamp REAL NOT NULL
        );
        """
    )
    for row in sessions:
        conn.execute(
            "INSERT INTO sessions"
            " (id, source, started_at, ended_at, last_activity_at, pinned, archived)"
            " VALUES (?, ?, ?, ?, ?, 0, 0)",
            (row["id"], row["source"], row["started_at"], row["ended_at"],
             row["last_activity_at"]),
        )
        payload = row.get("payload")
        if payload:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp)"
                " VALUES (?, 'user', ?, ?)",
                (row["id"], payload, row["last_activity_at"]),
            )
    conn.commit()
    conn.close()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """A Hermes home with an over-ceiling root store and a busy profile store."""
    root = tmp_path / "hermes"
    root.mkdir()
    now = time.time()
    old = now - 30 * 86400
    # Pin the store TTL to the suite's 14-day floor and keep every backup path
    # inside the temp root (the default /mnt/mainpc/hermes-backup is an
    # autofs mount a test must never touch).
    no_backups = tmp_path / "no-backups"
    (root / "config.yaml").write_text(
        "sessions:\n"
        "  retention_days: 14\n"
        "retention:\n"
        "  sessions:\n"
        "    root_backup_paths:\n"
        f"      - {no_backups}\n"
        "    store_backup_gate:\n"
        "      profile_backup_paths:\n"
        f"        - {no_backups}\n",
        encoding="utf-8",
    )
    _make_store(root / "state.db", [
        {"id": "old-root", "source": "cli", "started_at": old - 3600,
         "ended_at": old, "last_activity_at": old, "payload": "x" * 400_000},
    ])
    # Open session: over the ceiling, but never a prune candidate.
    _make_store(root / "profiles" / "builder" / "state.db", [
        {"id": "open-builder", "source": "cli", "started_at": now - 3600,
         "ended_at": None, "last_activity_at": now - 60, "payload": "y" * 400_000},
    ])
    return root


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _store_hashes(home: Path) -> dict[Path, str]:
    return {path: _sha(path) for path in sorted(home.rglob("state.db"))}


def _policy(no_backups: Path) -> SessionStorePolicy:
    return SessionStorePolicy(
        max_store_bytes=CEILING,
        min_age_days=14.0,
        headroom_bytes=0,
        root_backup_paths=(str(no_backups),),
        store_backup_gate=StoreBackupGatePolicy(profile_backup_paths=(str(no_backups),)),
    )


def _write_config(home: Path, no_backups: Path, *, enabled: bool) -> None:
    (home / "config.yaml").write_text(
        "sessions:\n"
        "  retention_days: 14\n"
        "retention:\n"
        "  sessions:\n"
        f"    enabled: {'true' if enabled else 'false'}\n"
        "    max_store_mb: 1\n"
        "    min_age_days: 14\n"
        "    headroom_mb: 0\n"
        "    root_backup_paths:\n"
        f"      - {no_backups}\n"
        "    store_backup_gate:\n"
        "      profile_backup_paths:\n"
        f"        - {no_backups}\n",
        encoding="utf-8",
    )


def _run_cli(home: Path, *args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run the real CLI against a temp home with a scrubbed environment."""
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("HERMES_") and key != "PYTHONPATH"}
    env["HERMES_HOME"] = str(home)
    env["HOME"] = str(home.parent)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--hermes-home", str(home), *args],
        capture_output=True, text=True, env=env, timeout=300, check=False,
    )


def test_missing_root_backup_skips_root_store_and_continues(home: Path, tmp_path: Path) -> None:
    """A live run with no usable backup skips the root store and prunes nothing."""
    before = _store_hashes(home)
    receipt = run_session_store_retention(
        home, policy=_policy(tmp_path / "no-backups"), dry_run=False)
    by_store = {store["store"]: store for store in receipt["stores"]}

    root = by_store["default"]
    assert root["status"] == "skipped_backup_gate"
    assert root["backup_gate"]["checked"] is True
    assert root["backup_gate"]["ok"] is False
    assert root["backup_gate"]["reason"]
    assert root["rows_selected"] > 0  # the plan existed; the gate stopped it
    assert root["rows_deleted"] == 0

    # The other stores still ran: builder is over ceiling but only has an open
    # session, so it is reported (not skipped by the root gate) and deletes nothing.
    assert by_store["builder"]["status"] != "skipped_backup_gate"
    assert by_store["builder"]["rows_deleted"] == 0
    assert receipt["fleet"]["rows_deleted"] == 0
    assert receipt["dry_run"] is False
    assert _store_hashes(home) == before


def test_cli_honors_store_overrides_and_store_backup_gate_from_config(home: Path) -> None:
    """The real CLI ``_policy()`` must keep every ``retention.sessions`` field.

    Regression for the config-drop defect: ``store_overrides`` (per-store
    ``max_store_mb``/``max_sessions``/``max_messages``) and
    ``store_backup_gate`` have no CLI flag, so forwarding only the pre-existing
    fields silently reset them to dataclass defaults on the scheduled cron path.
    """
    no_backups = home.parent / "no-backups"
    (home / "config.yaml").write_text(
        "sessions:\n"
        "  retention_days: 14\n"
        "retention:\n"
        "  sessions:\n"
        "    max_store_mb: 900\n"
        "    min_age_days: 14\n"
        "    headroom_mb: 0\n"
        "    root_backup_require: false\n"
        "    root_backup_paths:\n"
        f"      - {no_backups}\n"
        "    store_overrides:\n"
        "      default:\n"
        "        max_store_mb: 50\n"
        "        max_sessions: 2\n"
        "        max_messages: 10\n"
        "      builder:\n"
        "        max_store_mb: 3\n"
        "        max_sessions: 7\n"
        "        max_messages: 11\n"
        "    store_backup_gate:\n"
        "      enabled: false\n"
        "      profile_backup_paths:\n"
        f"        - {no_backups}\n"
        "      profile_backup_max_age_hours: 12\n"
        "      profile_backup_verify: attested_quick_check\n",
        encoding="utf-8",
    )
    # A third store with no override proves the global ceiling still applies.
    _make_store(home / "profiles" / "scout" / "state.db", [])

    proc = _run_cli(home, "--json", "--max-store-mb", "12")
    assert proc.returncode == 0, proc.stderr
    receipt = json.loads(proc.stdout)

    policy = receipt["policy"]
    assert policy["max_store_mb"] == 12  # CLI flag still overrides the global default
    assert policy["root_backup_require"] is False
    assert policy["store_overrides"] == {
        "default": {"max_store_mb": 50, "max_sessions": 2, "max_messages": 10},
        "builder": {"max_store_mb": 3, "max_sessions": 7, "max_messages": 11},
    }
    assert policy["store_backup_gate"] == {
        "enabled": False,
        "profile_backup_paths": [str(no_backups)],
        "profile_backup_max_age_hours": 12.0,
        "profile_backup_verify": "attested_quick_check",
    }
    assert policy["root_backup_paths"] == [str(no_backups)]

    by_store = {store["store"]: store for store in receipt["stores"]}
    assert by_store["default"]["ceiling"] == 50 * 1024 * 1024
    assert by_store["default"]["sessions_cap"] == 2
    assert by_store["default"]["messages_cap"] == 10
    assert by_store["builder"]["ceiling"] == 3 * 1024 * 1024
    assert by_store["builder"]["sessions_cap"] == 7
    assert by_store["builder"]["messages_cap"] == 11
    assert by_store["scout"]["ceiling"] == 12 * 1024 * 1024
    assert by_store["scout"]["sessions_cap"] is None
    assert by_store["scout"]["messages_cap"] is None


def test_cli_default_is_dry_run(home: Path) -> None:
    """The scheduled command with no mode flag deletes nothing."""
    before = _store_hashes(home)
    proc = _run_cli(home, "--summary")
    assert proc.returncode == 0, proc.stderr
    assert "mode=dry-run" in proc.stdout
    assert "deleted=0" in proc.stdout
    assert _store_hashes(home) == before


def test_if_enabled_downgrades_apply_to_dry_run(home: Path, tmp_path: Path) -> None:
    """The scheduled ``--apply --if-enabled`` is dry while the config flag is off."""
    _write_config(home, tmp_path / "no-backups", enabled=False)
    before = _store_hashes(home)
    proc = _run_cli(home, "--apply", "--if-enabled", "--summary")
    assert proc.returncode == 0, proc.stderr
    assert "mode=dry-run" in proc.stdout
    assert "downgraded to a dry run" in proc.stderr
    assert _store_hashes(home) == before


def test_apply_without_if_enabled_still_refuses(home: Path, tmp_path: Path) -> None:
    """A hand-run ``--apply`` keeps the loud refusal when the policy is disabled."""
    _write_config(home, tmp_path / "no-backups", enabled=False)
    proc = _run_cli(home, "--apply")
    assert proc.returncode == 3
    assert "refusing --apply" in proc.stderr


def test_kill_switch_short_circuits_every_store(home: Path, tmp_path: Path) -> None:
    """The env kill switch skips every store, even a forced apply, and deletes nothing."""
    before = _store_hashes(home)
    proc = _run_cli(home, "--apply", "--force", "--summary",
                    extra_env={KILL_SWITCH: "1"})
    assert proc.returncode == 3
    assert "mode=apply" in proc.stdout
    assert "kill_switch=true" in proc.stdout
    assert "default:skipped_kill_switch" in proc.stdout
    assert "deleted=0" in proc.stdout
    assert _store_hashes(home) == before

    receipt_path = next(part.split("=", 1)[1] for part in proc.stdout.split()
                        if part.startswith("receipt="))
    receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    assert receipt["kill_switch"] is True
    assert {store["status"] for store in receipt["stores"]} == {"skipped_kill_switch"}


def test_summary_line_names_the_receipt_and_skip_reason(home: Path, tmp_path: Path) -> None:
    """The one-line form is greppable and points at the JSON receipt."""
    receipt = run_session_store_retention(
        home, policy=_policy(tmp_path / "no-backups"), dry_run=False)
    line = receipt_summary_line(receipt)
    assert line.startswith("session-retention mode=apply ")
    assert "stores=2 " in line
    assert "skipped=default:skipped_backup_gate" in line
    assert f"receipt={receipt['receipt_path']}" in line
    assert Path(receipt["receipt_path"]).is_file()
    assert Path(receipt["manifest_path"]).is_file()


def test_root_backup_gate_accepts_fresh_integrity_ok_backup(tmp_path: Path) -> None:
    """A fresh backup that passes PRAGMA integrity_check satisfies the gate."""
    backup_dir = tmp_path / "backups"
    backup = backup_dir / "state.db"
    _make_store(backup, [])
    gate = root_backup_gate(_policy(backup_dir))
    assert gate.checked is True
    assert gate.ok is True
    assert gate.integrity == "ok"
    assert gate.path == str(backup)


def test_root_backup_gate_rejects_a_backup_that_fails_integrity_check(tmp_path: Path) -> None:
    """A corrupt backup never satisfies the gate, and the reason names the pragma."""
    backup_dir = tmp_path / "backups"
    backup = backup_dir / "state.db"
    backup_dir.mkdir(parents=True)
    backup.write_bytes(b"not a sqlite database\n" * 500)
    gate = root_backup_gate(_policy(backup_dir))
    assert gate.checked is True
    assert gate.ok is False
    assert gate.integrity != "ok"
    assert "integrity_check" in gate.reason
