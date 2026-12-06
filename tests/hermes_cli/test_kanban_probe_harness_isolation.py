"""Probe/dashboard harness backstop: nothing defaults to the live board.

The 2026-12-06 fixture cohort was written by plain scripts (not pytest), so the
refusal has to be callable without a test context. ``pin_scratch_kanban_home`` now
refuses a production-shaped target instead of quietly pinning one, and the eval scope
probe asserts before its first write.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import pytest

from hermes_cli import kanban_test_isolation as kti

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_bootstrap():
    path = REPO_ROOT / "scripts" / "kanban_board_load_bench" / "bootstrap.py"
    spec = importlib.util.spec_from_file_location("kanban_load_bench_bootstrap_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def bootstrap():
    return _load_bootstrap()


@pytest.fixture
def fake_real_root(tmp_path, monkeypatch):
    root = tmp_path / "prod-hermes"
    root.mkdir()
    monkeypatch.setattr(kti, "real_kanban_root", lambda: root)
    monkeypatch.setattr(kti, "_EXTRA_DENY_ROOTS", ())
    monkeypatch.delenv(kti.KANBAN_GUARD_BYPASS_ENV, raising=False)
    return root


def test_bench_harness_refuses_a_production_home(bootstrap, fake_real_root, monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    with pytest.raises(kti.KanbanLiveBoardRefused, match="production kanban DB"):
        bootstrap.pin_scratch_kanban_home(str(fake_real_root))
    assert "HERMES_KANBAN_HOME" not in __import__("os").environ


def test_bench_harness_pins_a_real_scratch_home(bootstrap, fake_real_root, tmp_path, monkeypatch):
    scratch = tmp_path / "bench-home"
    scratch.mkdir()
    monkeypatch.setenv("HERMES_KANBAN_DB", "/stale/pin/kanban.db")
    bootstrap.pin_scratch_kanban_home(str(scratch))
    import os

    assert os.environ["HERMES_KANBAN_HOME"] == str(scratch)
    assert os.environ["HERMES_HOME"] == str(scratch)
    assert "HERMES_KANBAN_DB" not in os.environ


def test_bench_harness_requires_an_explicit_home(bootstrap):
    parameter = inspect.signature(bootstrap.pin_scratch_kanban_home).parameters["home"]
    assert parameter.default is inspect.Parameter.empty


def test_scope_probe_asserts_before_its_first_write():
    """``evals/kanban_scope_probe.py`` runs at import: assert on the source order instead."""
    source = (REPO_ROOT / "evals" / "kanban_scope_probe.py").read_text(encoding="utf-8")
    assert "refuse_live_board" in source
    assert source.index("refuse_live_board") < source.index("kb.create_task")


def test_refuse_live_board_requires_allow_live_for_operator_flows(fake_real_root):
    live = fake_real_root / "kanban.db"
    with pytest.raises(kti.KanbanLiveBoardRefused):
        kti.refuse_live_board(live, op="probe")
    assert kti.refuse_live_board(live, op="operator", allow_live=True) == live
