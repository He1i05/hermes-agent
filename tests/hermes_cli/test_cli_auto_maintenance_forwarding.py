"""CLI startup auto-maintenance forwards the configured ``sessions.*`` knobs.

The CLI auto-maintenance path is inert upstream (its caller is not wired), but
it is a public seam: ``_run_state_db_auto_maintenance`` must forward every knob
the gateway native pass forwards, including ``admission_retention_days`` (the
bounded settled-admission cleanup), so a future wiring does not silently change
behavior between the CLI and the gateway.
"""

from __future__ import annotations

import pytest


class _FakeSessionDB:
    """Enough of the SessionDB surface for the maintenance pass under test."""

    def __init__(self, captured: dict):
        self.captured = captured

    def get_meta(self, key):
        return "1"

    def prune_empty_ghost_sessions(self, sessions_dir=None):
        return 0

    def finalize_orphaned_compression_sessions(self):
        return 0

    def maybe_auto_prune_and_vacuum(self, **kwargs):
        self.captured.update(kwargs)


def test_cli_auto_maintenance_forwards_admission_retention_and_vacuum(monkeypatch, tmp_path):
    from hermes_cli import cli_auto_maintenance

    captured: dict = {}
    monkeypatch.setattr(
        "hermes_cli.config.load_config",
        lambda: {"sessions": {
            "auto_prune": True,
            "retention_days": 60,
            "admission_retention_days": 14,
            "min_interval_hours": 24,
            "min_vacuum_interval_days": 30,
            "vacuum_after_prune": False,
        }},
    )
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)

    cli_auto_maintenance._run_state_db_auto_maintenance(_FakeSessionDB(captured))

    assert captured["retention_days"] == 60
    assert captured["admission_retention_days"] == 14
    assert captured["vacuum"] is False
    assert captured["sessions_dir"] == tmp_path / "sessions"


def test_cli_auto_maintenance_defaults_admission_retention_to_30(monkeypatch, tmp_path):
    from hermes_cli import cli_auto_maintenance

    captured: dict = {}
    monkeypatch.setattr(
        "hermes_cli.config.load_config",
        lambda: {"sessions": {"auto_prune": True}},
    )
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)

    cli_auto_maintenance._run_state_db_auto_maintenance(_FakeSessionDB(captured))
    assert captured["admission_retention_days"] == 30
