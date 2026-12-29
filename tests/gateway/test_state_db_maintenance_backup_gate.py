"""The gateway native auto-maintenance pass is gated by the per-store backup gate.

Card t_f1c60e21 (design §4/§6): ``run_auto_prune_and_vacuum`` deletes rows, so
the gateway's hourly profile-scoped pass must evaluate the same per-store backup
gate the nightly reaper uses — root via ``root_backup_*``, a profile via its
Layer-2 ``PROFILE-STORES.json`` attestation.  A failing gate logs the skip,
performs no prune/admission delete and stamps no ``last_auto_prune`` throttle,
so the next tick retries.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def _profile_backup(root: Path, name: str, *, epoch: float) -> Path:
    snap = root / "latest" / "hermes" / "profiles"
    db_path = snap / name / "state.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE t (x)")
        conn.commit()
    finally:
        conn.close()
    entry = {"status": "carried", "quick_check": "ok", "dst_bytes": db_path.stat().st_size,
             "carried_at_epoch": epoch}
    (snap / "PROFILE-STORES.json").write_text(
        json.dumps({"stores": {name: entry}}), encoding="utf-8")
    return db_path


@pytest.fixture
def gateway_setup(monkeypatch, tmp_path):
    """Gateway native pass wired to temp paths with the prune verb captured."""
    import gateway.run as gateway_run

    calls: list[dict] = []
    profile_dir = tmp_path / "home" / "profiles" / "builder"
    profile_dir.mkdir(parents=True)
    scope = SimpleNamespace(profile_dir=profile_dir, name="builder")
    backup_root = tmp_path / "backups"

    def config_for(gate_enabled: bool = True):
        return {
            "sessions": {"auto_prune": True, "retention_days": 90,
                         "admission_retention_days": 14, "vacuum_after_prune": False},
            "retention": {"sessions": {"store_backup_gate": {
                "enabled": gate_enabled,
                "profile_backup_paths": [str(backup_root)],
            }}},
        }

    state = {"config": config_for()}

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: state["config"])
    monkeypatch.setattr("persistence_assembly.profile_scope", lambda *a, **k: scope)
    monkeypatch.setattr("persistence_assembly.open_persistence",
                        lambda *a, **k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr("persistence_assembly.open_store_admin", lambda *a, **k: object())
    monkeypatch.setattr("gateway.session_ingress_media.native_inputs_root", lambda: tmp_path)
    monkeypatch.setattr("session_retention.run_auto_archive", lambda *a, **k: None)

    def prune(*args, **kwargs):
        calls.append(kwargs)
        return {"skipped": False, "pruned": 0, "admissions_pruned": 0,
                "reaped_open_empty": 0, "closed": 0, "vacuumed": False}

    monkeypatch.setattr("session_retention.run_auto_prune_and_vacuum", prune)
    return SimpleNamespace(run=gateway_run._housekeeping_state_db_maintenance,
                           calls=calls, state=state, backup_root=backup_root,
                           profile_dir=profile_dir, config_for=config_for)


def test_native_pass_skips_without_a_gate_attested_profile_backup(gateway_setup, caplog):
    with caplog.at_level("WARNING"):
        gateway_setup.run()
    assert gateway_setup.calls == []
    assert "backup gate failed" in caplog.text
    assert "profile_backup_missing" in caplog.text


def test_native_pass_proceeds_behind_an_attested_fresh_profile_backup(gateway_setup):
    _profile_backup(gateway_setup.backup_root, "builder", epoch=time.time() - 60.0)
    gateway_setup.run()
    assert len(gateway_setup.calls) == 1
    kwargs = gateway_setup.calls[0]
    assert kwargs["retention_days"] == 90
    assert kwargs["admission_retention_days"] == 14
    assert kwargs["vacuum"] is False


def test_native_pass_with_a_disabled_gate_proceeds(gateway_setup):
    gateway_setup.state["config"] = gateway_setup.config_for(gate_enabled=False)
    gateway_setup.run()
    assert len(gateway_setup.calls) == 1
