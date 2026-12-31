"""Per-store backstops, TTL-first age floor, backup gates and readiness (card t_f1c60e21).

Contract under test (approved design r1, ``t_dc3ad6a4``):

* the ceiling/row-cap planner's age floor is ``max(min_age_days, the store's own
  sessions.retention_days)`` — a backstop can never evict a session younger than
  the store's TTL pass would;
* ``retention.sessions.store_overrides.<store>`` carries ``max_store_mb``,
  ``max_sessions`` and ``max_messages`` (a missing key inherits the global);
  the walk stops only when effective bytes <= ceiling AND sessions <= cap AND
  messages <= cap, capped at 500 victims per store per run, and a covering set
  above the cap fails open (``insufficient_eligible``, nothing deleted);
* the backup gate covers every store: root via ``root_backup_*``, each profile
  via a fresh off-SD Layer-2 copy attested ``quick_check = ok`` in its
  ``PROFILE-STORES.json`` entry; dry-run records the gate for every store; a
  live-apply gate failure is ``skipped_backup_gate``;
* a held ``<db>.auto-maintenance.lock`` is ``skipped_lock_held`` (never a block,
  never a lock-free write);
* the receipt carries the G3b/G5b ``readiness`` gate arithmetic.

Every store is a synthetic ``state.db`` under ``tmp_path`` built on the real
persistence schema; no live Hermes store is opened.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from hermes_cli.session_store_retention import (
    SessionStorePolicy,
    StoreBackupGatePolicy,
    StoreOverride,
    StoreTarget,
    discover_stores,
    fleet_cap_sum_mb,
    fleet_cap_violation,
    plan_store,
    policy_from_config,
    profile_backup_gate,
    run_session_store_retention,
    store_retention_days,
)
from persistence_assembly import open_persistence, open_store_admin, profile_scope

DAY = 86400.0
MIB = 1024 * 1024
NOW = 1_800_000_000.0


def _make_store(home: Path, seeds: list[tuple[str, float, int]], *,
                ttl: float | None = 14.0) -> None:
    """Build ``home/state.db`` on the real schema with ``(id, age_days, payload)`` seeds."""
    home.mkdir(parents=True, exist_ok=True)
    if ttl is not None:
        (home / "config.yaml").write_text(f"sessions:\n  retention_days: {ttl:g}\n",
                                          encoding="utf-8")
    if not (home / "state.db").exists():
        with open_persistence(profile_scope(home=home), eager=True):
            pass
    conn = sqlite3.connect(home / "state.db")
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        with conn:
            for sid, age_days, payload in seeds:
                ts = NOW - age_days * DAY
                conn.execute(
                    "INSERT INTO sessions (id, source, started_at, ended_at, end_reason,"
                    " last_activity_at, pinned, archived, message_count)"
                    " VALUES (?, 'tui', ?, ?, 'done', ?, 0, 0, 1)",
                    (sid, ts - 600.0, ts, ts),
                )
                if payload > 0:
                    conn.execute(
                        "INSERT INTO messages (session_id, role, content, timestamp,"
                        " active, compacted) VALUES (?, 'tool', zeroblob(?), ?, 1, 0)",
                        (sid, payload, ts),
                    )
    finally:
        conn.close()


def _policy(**overrides) -> SessionStorePolicy:
    """A gate-off policy (tests that exercise gates pass their own)."""
    values = dict(
        min_age_days=14.0,
        headroom_bytes=0,
        root_backup_require=False,
        store_backup_gate=StoreBackupGatePolicy(enabled=False),
    )
    values.update(overrides)
    return SessionStorePolicy(**values)


def _store_row(receipt: dict, name: str = "default") -> dict:
    matches = [row for row in receipt["stores"] if row["store"] == name]
    assert len(matches) == 1, f"expected one {name!r} store row: {receipt['stores']}"
    return matches[0]


def _run(home: Path, policy: SessionStorePolicy, *, dry_run: bool, tmp_path: Path,
         tag: str, **kwargs) -> dict:
    return run_session_store_retention(
        home, policy=policy, dry_run=dry_run, now=NOW,
        receipt_path=tmp_path / f"{tag}.json", manifest_path=tmp_path / f"{tag}.manifest.txt",
        **kwargs,
    )


def _ids(home: Path) -> set[str]:
    with closing(sqlite3.connect(home / "state.db")) as conn:
        return {row[0] for row in conn.execute("SELECT id FROM sessions")}


def _effective(home: Path) -> int:
    """The store's live bytes, measured through the planner's own public seam."""
    plan = plan_store(
        discover_stores(home)[0],
        _policy(max_store_bytes=1 << 50),
        now=NOW,
    )
    assert plan.status == "under_ceiling" and plan.sizes is not None
    return plan.sizes.effective_bytes


def _over_by(home: Path, margin: int = 64_000) -> int:
    """A ceiling that leaves exactly ``margin`` bytes of overshoot."""
    return _effective(home) - margin


# --------------------------------------------------------------------------- age floor


def test_store_retention_days_defaults_to_90_when_absent(tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    assert store_retention_days(home) == 90.0
    (home / "config.yaml").write_text("sessions:\n  retention_days: 60\n", encoding="utf-8")
    assert store_retention_days(home) == 60.0


def test_age_floor_is_the_stores_own_ttl_not_the_global_14(tmp_path: Path):
    """A 60-day session is never a ceiling victim of a store with retention_days 90."""
    home = tmp_path / "home"
    _make_store(home, [("s-120", 120, MIB), ("s-60", 60, MIB), ("s-45", 45, MIB)],
                ttl=90.0)
    target = discover_stores(home)[0]
    over = plan_store(target, _policy(max_store_bytes=_over_by(home)), now=NOW)
    assert over.status == "planned", over.detail
    assert over.limits is not None and over.limits.min_age_days == 90.0
    assert over.min_age_cutoff == NOW - 90 * DAY
    assert over.classification is not None
    assert [row.session_id for row in over.classification.eligible] == ["s-120"]
    assert over.classification.skipped["too_young"] == 2
    assert [row.session_id for row in over.selection.victims] == ["s-120"]

    # Lowering the store's own TTL opens the eligibles; the floor is structural.
    home2 = tmp_path / "home2"
    _make_store(home2, [("s-120", 120, MIB), ("s-60", 60, MIB), ("s-45", 45, MIB)], ttl=30.0)
    over2 = plan_store(discover_stores(home2)[0],
                       _policy(max_store_bytes=_over_by(home2)), now=NOW)
    assert over2.status == "planned", over2.detail
    assert over2.limits is not None and over2.limits.min_age_days == 30.0
    assert [row.session_id for row in over2.classification.eligible] == ["s-120", "s-60", "s-45"]
    assert over2.selection.victims[0].session_id == "s-120"


def test_a_bad_min_age_override_cannot_lower_the_store_ttl_floor(tmp_path: Path):
    home = tmp_path / "home"
    _make_store(home, [("s-60", 60, MIB)], ttl=90.0)
    plan = plan_store(discover_stores(home)[0], _policy(min_age_days=1.0, max_store_bytes=1),
                      now=NOW)
    assert plan.limits is not None and plan.limits.min_age_days == 90.0
    assert plan.classification is not None and plan.classification.eligible == ()


# --------------------------------------------------------------------------- overrides


def test_store_overrides_enforce_row_caps_and_stop_when_all_dimensions_covered(tmp_path: Path):
    home = tmp_path / "home"
    _make_store(home, [(f"s-{index}", 100 - index, 200_000) for index in range(4)])
    target = discover_stores(home)[0]

    sessions_cap = plan_store(
        target,
        _policy(max_store_bytes=1 << 50, store_overrides={"default": StoreOverride(max_sessions=2)}),
        now=NOW,
    )
    assert sessions_cap.status == "planned", sessions_cap.detail
    assert sessions_cap.sessions_total == 4
    assert sessions_cap.limits is not None and sessions_cap.limits.max_sessions == 2
    assert sessions_cap.sessions_over == 2
    assert [row.session_id for row in sessions_cap.selection.victims] == ["s-0", "s-1"]

    messages_cap = plan_store(
        target,
        _policy(max_store_bytes=1 << 50, store_overrides={"default": StoreOverride(max_messages=1)}),
        now=NOW,
    )
    assert messages_cap.status == "planned", messages_cap.detail
    assert messages_cap.messages_over == 3
    assert [row.session_id for row in messages_cap.selection.victims] == ["s-0", "s-1", "s-2"]

    # A key the override omits inherits the global: max_store_mb alone, row caps off.
    ceiling_only = plan_store(
        target,
        _policy(max_store_bytes=1 << 50,
                store_overrides={"default": StoreOverride(max_store_mb=1)}),
        now=NOW,
    )
    assert ceiling_only.status in {"planned", "under_ceiling"}
    assert ceiling_only.limits is not None
    assert ceiling_only.limits.max_store_bytes == MIB
    assert ceiling_only.limits.max_sessions is None and ceiling_only.limits.max_messages is None

    # Under every backstop the expensive scan is skipped entirely.
    quiet = plan_store(target, _policy(max_store_bytes=1 << 50), now=NOW)
    assert quiet.status == "under_ceiling"


def test_policy_from_config_parses_overrides_and_gate():
    policy = policy_from_config({
        # 1200 = base x 2 stores, so the two overrides fit the fleet ceiling exactly.
        "max_store_mb": 1200,
        "store_overrides": {
            "builder": {"max_store_mb": 1200, "max_sessions": 1150, "max_messages": 160000},
            "scout": {"max_sessions": 1350},
        },
        "store_backup_gate": {
            "enabled": True,
            "profile_backup_paths": ["/tmp/backups"],
            "profile_backup_max_age_hours": 96,
            "profile_backup_verify": "attested_quick_check",
        },
    })
    builder = policy.store_overrides["builder"]
    assert (builder.max_store_mb, builder.max_sessions, builder.max_messages) == (1200, 1150, 160000)
    assert policy.store_overrides["scout"].max_store_mb is None
    assert policy.store_backup_gate.profile_backup_paths == ("/tmp/backups",)
    assert policy.store_backup_gate.profile_backup_max_age_hours == 96.0
    assert policy.store_backup_gate.enabled is True


# 6 stores x max_store_mb 1000 = 6000 MiB fleet ceiling.
FLEET_CEILING_MIB = 6000


def test_fleet_cap_sum_rejects_over_budget_caps():
    """The audit's 6,780 MiB cap table cannot pass: the error names sum and ceiling."""
    over = {
        "max_store_mb": 1000,
        "store_overrides": {
            "default": {"max_store_mb": 1500},
            "builder": {"max_store_mb": 2400},
            "scout": {"max_store_mb": 2100},
            "wiki-keeper": {"max_store_mb": 500},
            "reviewer": {"max_store_mb": 250},
            "acer-worker": {"max_store_mb": 30},
        },
    }
    assert fleet_cap_sum_mb(over) == (6780, FLEET_CEILING_MIB)
    violation = fleet_cap_violation(over)
    assert violation is not None
    assert "6780" in violation and str(FLEET_CEILING_MIB) in violation
    with pytest.raises(ValueError) as excinfo:
        policy_from_config(over)
    assert "6780" in str(excinfo.value) and str(FLEET_CEILING_MIB) in str(excinfo.value)


def test_fleet_cap_sum_rejects_an_override_inheriting_the_base_cap_over_budget():
    """A store that overrides only row caps still counts at the base max_store_mb."""
    section = {
        "max_store_mb": 1000,
        "store_overrides": {
            "default": {"max_store_mb": 1400},
            "builder": {"max_store_mb": 2100},
            "scout": {"max_store_mb": 1800},
            "wiki-keeper": {"max_store_mb": 500},
            "reviewer": {"max_sessions": 150},  # inherits 1000 MiB -> sum 6,830 MiB
            "acer-worker": {"max_store_mb": 30},
        },
    }
    assert fleet_cap_sum_mb(section) == (6830, FLEET_CEILING_MIB)
    assert fleet_cap_violation(section) is not None


def test_fleet_cap_sum_accepts_reconciled_production_caps():
    """The reconciled production table (5,980 MiB) is accepted and parses unchanged."""
    section = {
        "max_store_mb": 1000,
        "store_overrides": {
            "default": {"max_store_mb": 1400, "max_sessions": 1750, "max_messages": 130000},
            "builder": {"max_store_mb": 2100, "max_sessions": 1800, "max_messages": 270000},
            "scout": {"max_store_mb": 1800, "max_sessions": 1800, "max_messages": 145000},
            "wiki-keeper": {"max_store_mb": 500, "max_sessions": 950, "max_messages": 55000},
            "reviewer": {"max_store_mb": 150, "max_sessions": 150, "max_messages": 10000},
            "acer-worker": {"max_store_mb": 30, "max_sessions": 25, "max_messages": 500},
        },
    }
    assert fleet_cap_sum_mb(section) == (5980, FLEET_CEILING_MIB)
    assert fleet_cap_violation(section) is None
    policy = policy_from_config(section)
    assert {name: override.max_store_mb for name, override in policy.store_overrides.items()} == {
        "default": 1400,
        "builder": 2100,
        "scout": 1800,
        "wiki-keeper": 500,
        "reviewer": 150,
        "acer-worker": 30,
    }


def test_covering_set_above_the_victim_cap_fails_open(tmp_path: Path):
    home = tmp_path / "home"
    _make_store(home, [(f"s-{index}", 100 - index, 100_000) for index in range(5)])
    policy = _policy(max_store_bytes=1 << 50, max_victims_per_store=2,
                     store_overrides={"default": StoreOverride(max_sessions=1)})
    plan = plan_store(discover_stores(home)[0], policy, now=NOW)
    assert plan.status == "insufficient_eligible"
    assert plan.selection is not None and not plan.selection.covered
    assert "victim cap" in plan.detail

    before = _ids(home)
    receipt = _run(home, policy, dry_run=False, tmp_path=tmp_path, tag="cap")
    row = _store_row(receipt)
    assert row["status"] == "insufficient_eligible"
    assert row["rows_selected"] == 0 and row["rows_deleted"] == 0
    assert _ids(home) == before


# --------------------------------------------------------------------------- readiness


def test_readiness_gate_arithmetic(tmp_path: Path):
    home = tmp_path / "home"
    _make_store(home, [("s-1", 100, MIB)])
    no_backup = tmp_path / "no-backups"

    ready = _run(home, _policy(max_store_bytes=1 << 50), dry_run=True,
                 tmp_path=tmp_path, tag="ready")
    assert ready["readiness"]["phase1_ready"] is True
    assert ready["readiness"]["phase2_ready"] is True
    assert ready["readiness"]["stores_not_ready"] == []

    retired = _run(home, _policy(max_store_bytes=_over_by(home)), dry_run=True,
                   tmp_path=tmp_path, tag="victim")
    assert retired["readiness"]["phase1_ready"] is False
    reasons = retired["readiness"]["stores_not_ready"][0]["reasons"]
    assert any(reason.startswith("rows_selected=") for reason in reasons)
    assert any(reason.startswith("over_by=") for reason in reasons)

    # Under every backstop, but the per-store backup gate fails -> not ready.
    gated = _run(
        home,
        _policy(max_store_bytes=1 << 50, root_backup_require=True,
                root_backup_paths=(str(no_backup),),
                store_backup_gate=StoreBackupGatePolicy(enabled=True,
                                                        profile_backup_paths=(str(no_backup),))),
        dry_run=True, tmp_path=tmp_path, tag="gated",
    )
    assert gated["readiness"]["phase1_ready"] is False
    assert "backup_gate" in gated["readiness"]["stores_not_ready"][0]["reasons"]
    row = _store_row(gated)
    assert row["backup_gate"]["checked"] is True and row["backup_gate"]["ok"] is False


# --------------------------------------------------------------------------- profile backup gate


def _profile_backup(root: Path, name: str, *, epoch: float, status: str = "carried",
                    quick_check: str | None = "ok", dst_bytes: int | None = None,
                    make_db: bool = True) -> Path:
    """Write ``<root>/latest/hermes/profiles/<name>/state.db`` + ``PROFILE-STORES.json``."""
    return _snapshot_profile_backup(root / "latest", name, epoch=epoch, status=status,
                                    quick_check=quick_check, dst_bytes=dst_bytes,
                                    make_db=make_db)


def _snapshot_profile_backup(snapshot: Path, name: str, *, epoch: float, status: str = "carried",
                             quick_check: str | None = "ok", dst_bytes: int | None = None,
                             make_db: bool = True) -> Path:
    """Write ``<snapshot>/hermes/profiles/<name>/state.db`` + ``PROFILE-STORES.json``."""
    snap = snapshot / "hermes" / "profiles"
    db_path = snap / name / "state.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    if make_db:
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("CREATE TABLE t (x)")
            conn.commit()
        finally:
            conn.close()
    os.utime(db_path, (epoch, epoch))
    size = db_path.stat().st_size
    entry: dict = {"status": status, "dst_bytes": size if dst_bytes is None else dst_bytes,
                   "carried_at_epoch": epoch}
    if quick_check is not None:
        entry["quick_check"] = quick_check
    manifest = snap / "PROFILE-STORES.json"
    existing = json.loads(manifest.read_text()) if manifest.exists() else {"stores": {}}
    existing["stores"][name] = entry
    manifest.write_text(json.dumps(existing), encoding="utf-8")
    return db_path


def _profile_target(tmp_path: Path) -> StoreTarget:
    home = tmp_path / "profiles" / "builder"
    _make_store(home, [("p-1", 100, 1024)])
    return StoreTarget(name="builder", home=home, db_path=home / "state.db")


def test_profile_backup_gate_passes_with_attested_fresh_copy(tmp_path: Path):
    target = _profile_target(tmp_path)
    root = tmp_path / "backups"
    _profile_backup(root, "builder", epoch=NOW - 3600.0)
    gate = profile_backup_gate(
        target, StoreBackupGatePolicy(profile_backup_paths=(str(root),)), now=NOW)
    assert gate.checked is True and gate.ok is True
    assert gate.integrity == "ok"
    assert gate.path and gate.path.endswith("profiles/builder/state.db")


def test_profile_backup_gate_rejects_missing_stale_unattested_and_size_mismatch(tmp_path: Path):
    target = _profile_target(tmp_path)
    policy = StoreBackupGatePolicy(profile_backup_paths=(str(tmp_path / "backups"),))

    missing = profile_backup_gate(target, policy, now=NOW)
    assert missing.checked is True and missing.ok is False
    assert missing.reason.startswith("profile_backup_missing")

    root = tmp_path / "backups"
    _profile_backup(root, "builder", epoch=NOW - 100 * 3600.0)
    stale = profile_backup_gate(target, policy, now=NOW)
    assert stale.ok is False and stale.reason.startswith("profile_backup_stale")

    _profile_backup(root, "builder", epoch=NOW - 3600.0, status="carried-forward",
                    quick_check=None)
    unattested = profile_backup_gate(target, policy, now=NOW)
    assert unattested.ok is False
    assert unattested.reason.startswith("profile_backup_unattested")

    _profile_backup(root, "builder", epoch=NOW - 3600.0, quick_check="not ok")
    bad_check = profile_backup_gate(target, policy, now=NOW)
    assert bad_check.ok is False and bad_check.reason.startswith("profile_backup_unattested")

    _profile_backup(root, "builder", epoch=NOW - 3600.0, dst_bytes=1)
    mismatch = profile_backup_gate(target, policy, now=NOW)
    assert mismatch.ok is False
    assert mismatch.reason.startswith("profile_backup_size_mismatch")

    _profile_backup(root, "builder", epoch=NOW - 3600.0, status="failed")
    failed = profile_backup_gate(target, policy, now=NOW)
    assert failed.ok is False and failed.reason.startswith("profile_backup_status")

    # A manifest-less snapshot falls back to a bounded direct quick_check.
    (root / "latest" / "hermes" / "profiles" / "PROFILE-STORES.json").unlink()
    direct = profile_backup_gate(target, policy, now=NOW)
    assert direct.ok is True and direct.reason == "manifest_unreadable_quick_check"


def test_profile_backup_gate_discovers_symlinked_latest_and_dated_snapshots(tmp_path: Path):
    """The fleet layout: dated snapshot + ``latest`` symlink, and a dated root alone."""
    target = _profile_target(tmp_path)
    root = tmp_path / "backups"
    dated = root / "2026-12-30"
    _snapshot_profile_backup(dated, "builder", epoch=NOW - 3600.0)
    (root / "latest").symlink_to(dated, target_is_directory=True)
    policy = StoreBackupGatePolicy(profile_backup_paths=(str(root),))

    linked = profile_backup_gate(target, policy, now=NOW)
    assert linked.checked is True and linked.ok is True
    assert linked.integrity == "ok"
    assert linked.path and linked.path.endswith("profiles/builder/state.db")

    (root / "latest").unlink()
    dated_only = profile_backup_gate(target, policy, now=NOW)
    assert dated_only.ok is True and dated_only.integrity == "ok"


def test_profile_backup_gate_discovers_a_snapshot_root_directory(tmp_path: Path):
    """``profile_backup_paths`` may name a snapshot dir itself (no latest/date wrapper)."""
    target = _profile_target(tmp_path)
    root = tmp_path / "backups"
    _snapshot_profile_backup(root, "builder", epoch=NOW - 3600.0)
    gate = profile_backup_gate(
        target, StoreBackupGatePolicy(profile_backup_paths=(str(root),)), now=NOW)
    assert gate.checked is True and gate.ok is True
    assert gate.integrity == "ok"


def test_profile_backup_gate_missing_profile_under_readable_root_fails_closed(tmp_path: Path):
    target = _profile_target(tmp_path)
    root = tmp_path / "backups"
    _snapshot_profile_backup(root / "latest", "scout", epoch=NOW - 3600.0)
    gate = profile_backup_gate(
        target, StoreBackupGatePolicy(profile_backup_paths=(str(root),)), now=NOW)
    assert gate.checked is True and gate.ok is False
    assert gate.reason.startswith("profile_backup_missing")


def test_profile_backup_gate_reports_unreadable_root_instead_of_missing(tmp_path: Path, monkeypatch):
    """An unreachable backup mount fails closed with its own reason, not 'missing'."""
    import errno

    from hermes_cli import session_store_retention as retention

    target = _profile_target(tmp_path)
    root = tmp_path / "backups"
    root.mkdir()
    real_scandir = os.scandir

    def failing_scandir(path="."):
        if Path(path) == root:
            raise OSError(errno.EIO, "backup host unreachable")
        return real_scandir(path)

    monkeypatch.setattr(retention.os, "scandir", failing_scandir)
    gate = profile_backup_gate(
        target, StoreBackupGatePolicy(profile_backup_paths=(str(root),)), now=NOW)
    assert gate.checked is True and gate.ok is False
    assert gate.reason.startswith("profile_backup_unreadable")
    assert str(root) in gate.reason


def test_profile_backup_gate_reports_unreadable_copy_instead_of_missing(tmp_path: Path):
    """A copy whose metadata cannot be read fails closed as unreadable, not missing.

    A ``state.db`` symlink loop (ELOOP) stands in for a mount whose directory
    reads fail: the old glob discovery swallowed the stat error and reported
    ``profile_backup_missing``.
    """
    target = _profile_target(tmp_path)
    root = tmp_path / "backups"
    dated = root / "2026-12-30"
    _snapshot_profile_backup(dated, "builder", epoch=NOW - 3600.0)
    db_path = dated / "hermes" / "profiles" / "builder" / "state.db"
    db_path.unlink()
    db_path.symlink_to(db_path)
    (root / "latest").symlink_to(dated, target_is_directory=True)
    gate = profile_backup_gate(
        target, StoreBackupGatePolicy(profile_backup_paths=(str(root),)), now=NOW)
    assert gate.checked is True and gate.ok is False
    assert gate.reason.startswith("profile_backup_unreadable")
    assert str(db_path) in gate.reason


def test_gate_disabled_by_policy_is_not_a_refusal(tmp_path: Path):
    target = _profile_target(tmp_path)
    gate = profile_backup_gate(target, StoreBackupGatePolicy(enabled=False), now=NOW)
    assert gate.checked is False and gate.ok is True


# --------------------------------------------------------------------------- dry-run vs apply


def test_dry_run_records_the_gate_for_every_store_and_apply_skips_profile_without_backup(
    tmp_path: Path,
):
    home = tmp_path / "home"
    _make_store(home, [("r-1", 100, 200_000)])
    _make_store(home / "profiles" / "builder", [("p-1", 100, 200_000)])
    no_backup = tmp_path / "no-backups"
    policy = SessionStorePolicy(
        max_store_bytes=_effective(home) - 100_000, headroom_bytes=0, min_age_days=14.0,
        root_backup_require=True, root_backup_paths=(str(no_backup),),
        store_backup_gate=StoreBackupGatePolicy(profile_backup_paths=(str(no_backup),)),
    )

    dry = _run(home, policy, dry_run=True, tmp_path=tmp_path, tag="gates-dry")
    for row in dry["stores"]:
        assert row["backup_gate"]["checked"] is True
        assert row["backup_gate"]["ok"] is False
        assert row["backup_gate"]["reason"]
        assert row["status"] == "dry_run"
        assert row["rows_selected"] > 0
    assert dry["readiness"]["phase1_ready"] is False

    applied = _run(home, policy, dry_run=False, tmp_path=tmp_path, tag="gates-apply")
    assert {row["status"] for row in applied["stores"]} == {"skipped_backup_gate"}
    assert applied["fleet"]["rows_deleted"] == 0
    assert _ids(home) == {"r-1"}
    assert _ids(home / "profiles" / "builder") == {"p-1"}


def test_apply_prunes_a_profile_store_behind_its_attested_backup(tmp_path: Path):
    home = tmp_path / "home"
    _make_store(home / "profiles" / "builder", [("p-1", 100, 200_000), ("p-2", 1, 1024)])
    backup_root = tmp_path / "backups"
    _profile_backup(backup_root, "builder", epoch=NOW)
    policy = SessionStorePolicy(
        max_store_bytes=_over_by(home / "profiles" / "builder"), headroom_bytes=0,
        min_age_days=14.0,
        root_backup_require=False,
        store_backup_gate=StoreBackupGatePolicy(profile_backup_paths=(str(backup_root),)),
    )
    receipt = _run(home, policy, dry_run=False, tmp_path=tmp_path, tag="profile-apply",
                   store_names=["builder"])
    row = _store_row(receipt, "builder")
    assert row["status"] == "pruned", row.get("detail")
    assert row["backup_gate"]["ok"] is True
    assert _ids(home / "profiles" / "builder") == {"p-2"}


def test_verify_backup_integrity_runs_the_root_full_check_in_dry_run(tmp_path: Path):
    home = tmp_path / "home"
    _make_store(home, [("r-1", 100, 200_000)])
    backups = tmp_path / "backups"
    backups.mkdir()
    import shutil

    shutil.copy2(home / "state.db", backups / "state.db")
    os.utime(backups / "state.db", (NOW, NOW))
    policy = SessionStorePolicy(
        max_store_bytes=100_000, headroom_bytes=0, min_age_days=14.0,
        root_backup_require=True, root_backup_paths=(str(backups),),
        store_backup_gate=StoreBackupGatePolicy(enabled=False),
    )
    plain = _run(home, policy, dry_run=True, tmp_path=tmp_path, tag="attest")
    assert _store_row(plain)["backup_gate"]["integrity"] == "not_checked"
    assert _store_row(plain)["backup_gate"]["ok"] is True

    verified = _run(home, policy, dry_run=True, tmp_path=tmp_path, tag="verified",
                    verify_backup_integrity=True)
    assert _store_row(verified)["backup_gate"]["integrity"] == "ok"
    assert _store_row(verified)["backup_gate"]["ok"] is True


TRADING_ARTEFACTS = ("trade_journal.db", "pipeline_instances.t",
                     "performance_log.json", "version_comparisons.json")


def _trading_sentinels(home: Path) -> dict[str, str]:
    """Write trading artefacts beside a store; return their sha256 digests."""
    home.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    for name in TRADING_ARTEFACTS:
        path = home / name
        if name.endswith(".db"):
            with closing(sqlite3.connect(path)) as conn:
                conn.execute("CREATE TABLE IF NOT EXISTS trades (id INTEGER PRIMARY KEY, pnl REAL)")
                conn.execute("INSERT INTO trades (pnl) VALUES (1.5)")
                conn.commit()
        else:
            path.write_text("trading-data\n", encoding="utf-8")
        digests[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def test_trading_databases_are_never_opened_or_modified(tmp_path: Path):
    """The retention pass only ever discovers ``state.db`` stores, never trading DBs."""
    home = tmp_path / "home"
    _make_store(home, [("s-1", 100, 200_000), ("s-2", 1, 1024)])
    _make_store(home / "profiles" / "builder", [("p-1", 100, 200_000)])
    before = {**_trading_sentinels(home), **_trading_sentinels(home / "profiles" / "builder")}

    assert {target.name for target in discover_stores(home)} == {"default", "builder"}
    policy = _policy(max_store_bytes=_over_by(home))
    dry = _run(home, policy, dry_run=True, tmp_path=tmp_path, tag="trade-dry")
    applied = _run(home, policy, dry_run=False, tmp_path=tmp_path, tag="trade-apply")
    assert dry["fleet"]["stores"] == 2 and applied["fleet"]["stores"] == 2
    assert applied["fleet"]["rows_deleted"] >= 1
    for path_str, digest in before.items():
        assert hashlib.sha256(Path(path_str).read_bytes()).hexdigest() == digest


def test_apply_skips_the_store_when_the_auto_maintenance_lock_is_held(tmp_path: Path):
    home = tmp_path / "home"
    _make_store(home, [("r-1", 100, 200_000)])
    policy = _policy(max_store_bytes=_over_by(home))
    admin = open_store_admin(profile_scope(home=home), read_only=False)
    held = admin.try_acquire_auto_maintenance_lock()
    assert held is not None
    try:
        blocked = _run(home, policy, dry_run=False, tmp_path=tmp_path, tag="locked")
        row = _store_row(blocked)
        assert row["status"] == "skipped_lock_held"
        assert row["rows_deleted"] == 0
        assert _ids(home) == {"r-1"}
    finally:
        admin.release_auto_maintenance_lock(held)

    allowed = _run(home, policy, dry_run=False, tmp_path=tmp_path, tag="unlocked")
    row = _store_row(allowed)
    assert row["status"] == "pruned"
    assert _ids(home) == set()
