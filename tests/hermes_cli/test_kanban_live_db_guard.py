"""Live-board test-isolation guard (hermes_cli.kanban_test_isolation).

Failing case for the 2026-12-06 incident: a pytest process that inherits the
dispatcher's ``HERMES_KANBAN_DB`` pin used to resolve (and write) the operator's
board no matter what ``HERMES_HOME`` said; a "temp" home under ``~/.hermes`` used
to collapse back to it. Both now fail closed.

Positive control: a plain hermetic board (temp home outside the Hermes root) still
opens and writes, and the documented escape hatch still works.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import hermes_constants
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_test_isolation as kti


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB (hermetic scratch board)."""
    home = tmp_path / "scratch-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def fake_production_root(tmp_path, monkeypatch):
    """A stand-in for the operator's root, registered as a deny root.

    Never the real ``~/.hermes``: proving refusal must not stat (let alone open)
    the operator's board, so the guard's deny root is injected here.
    """
    root = tmp_path / "prod-hermes"
    root.mkdir()
    monkeypatch.setattr(kti, "_EXTRA_DENY_ROOTS", (root,))
    monkeypatch.setattr(kti, "_BYPASS", False)
    monkeypatch.delenv(kti.KANBAN_GUARD_BYPASS_ENV, raising=False)
    return root


# ---------------------------------------------------------------------------
# Failing case: production board shapes are refused under pytest
# ---------------------------------------------------------------------------


def test_guard_is_armed_under_pytest():
    assert kti.in_test_context() is True


def test_resolver_refuses_production_root_board(fake_production_root, kanban_home, monkeypatch):
    """The real leak vector: a production-shaped path resolves under pytest."""
    live = fake_production_root / "kanban.db"
    with pytest.raises(kti.KanbanLiveBoardRefused, match="production kanban DB"):
        kti.assert_isolated_db_path(live, op="test")
    # And through the actual resolver: an inherited HERMES_KANBAN_DB pin outranks
    # HERMES_HOME, which is exactly how the 31 fixtures landed on the live board.
    monkeypatch.setenv("HERMES_KANBAN_DB", str(live))
    with pytest.raises(kti.KanbanLiveBoardRefused, match="production kanban DB"):
        kb.kanban_db_path()
    assert not live.exists(), "the guard must refuse BEFORE any file is created"


def test_connect_refuses_explicit_production_db_path(fake_production_root, kanban_home):
    live = fake_production_root / "kanban.db"
    with pytest.raises(kti.KanbanLiveBoardRefused):
        kbc.connect(live)
    assert not live.exists()
    with pytest.raises(kti.KanbanLiveBoardRefused):
        kbc.init_db(live)
    assert not live.exists()


def test_guard_refuses_named_board_shape(fake_production_root, kanban_home):
    named = fake_production_root / "kanban" / "boards" / "release" / "kanban.db"
    with pytest.raises(kti.KanbanLiveBoardRefused):
        kti.assert_isolated_db_path(named, op="test")
    assert not named.exists()


def test_error_names_resolved_path_and_hermes_home(fake_production_root, kanban_home, monkeypatch):
    live = fake_production_root / "kanban.db"
    monkeypatch.setenv("HERMES_HOME", "/somewhere/else")
    with pytest.raises(kti.KanbanLiveBoardRefused) as excinfo:
        kti.assert_isolated_db_path(live, op="test")
    message = str(excinfo.value)
    assert str(live.resolve()) in message
    assert "HERMES_HOME='/somewhere/else'" in message
    assert kti.KANBAN_GUARD_BYPASS_ENV in message


# ---------------------------------------------------------------------------
# Positive controls: hermetic boards and the documented escape hatch still work
# ---------------------------------------------------------------------------


def test_scratch_board_outside_the_root_is_allowed(fake_production_root, kanban_home):
    scratch = Path(os.environ["HERMES_KANBAN_HOME"]) / "kanban.db"
    assert kti.assert_isolated_db_path(scratch, op="test") == scratch
    assert scratch.exists(), "fixture's hermetic board must really have been created"


def test_scratch_home_inside_the_root_is_still_allowed_when_pinned(fake_production_root, tmp_path, monkeypatch):
    """``<root>/kanban/workspaces/<task>/`` is a legitimate scratch board, not production."""
    workspace_home = fake_production_root / "kanban" / "workspaces" / "t_abc" / "home"
    workspace_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(workspace_home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    assert kb.kanban_db_path() == workspace_home / "kanban.db"


def test_bypass_env_allows_a_production_shaped_board(fake_production_root, kanban_home, monkeypatch):
    live = fake_production_root / "kanban.db"
    monkeypatch.setenv(kti.KANBAN_GUARD_BYPASS_ENV, "1")
    assert kti.assert_isolated_db_path(live, op="test") == live
    with kbc.connect(live) as conn:
        kb.create_task(conn, title="operator flow")
    assert live.exists()


@pytest.mark.live_system_guard_bypass
def test_live_system_guard_bypass_marker_disarms_the_guard(tmp_path, monkeypatch):
    root = tmp_path / "prod-hermes"
    root.mkdir()
    monkeypatch.setattr(kti, "_EXTRA_DENY_ROOTS", (root,))
    assert kti._BYPASS is True
    assert kti.assert_isolated_db_path(root / "kanban.db", op="test")


# ---------------------------------------------------------------------------
# Root resolution: a scratch home under ~/.hermes must stop collapsing to the root
# ---------------------------------------------------------------------------


def test_in_tree_scratch_home_is_its_own_root(tmp_path):
    """The amplifier behind the leak: ``HERMES_HOME=<temp under ~/.hermes>`` was a no-op."""
    native = tmp_path / ".hermes"
    native.mkdir()
    scratch = native / "profiles" / "builder" / "cache" / "scratch" / "h"
    scratch.mkdir(parents=True)
    assert hermes_constants._hermes_root_of(native, scratch) == scratch


def test_documented_root_and_profile_layout_still_collapse(tmp_path):
    native = tmp_path / ".hermes"
    native.mkdir()
    profile = native / "profiles" / "builder"
    profile.mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    assert hermes_constants._hermes_root_of(native, native) == native
    assert hermes_constants._hermes_root_of(native, profile) == native
    assert hermes_constants._hermes_root_of(native, outside) == outside
    assert hermes_constants._hermes_root_of(native, None) == native


def test_default_root_honours_an_in_tree_scratch_home(tmp_path, monkeypatch):
    """End to end through the memoised resolver: pinning HERMES_HOME now isolates."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    native = tmp_path / ".hermes"
    scratch = native / "profiles" / "builder" / "cache" / "scratch" / "h"
    scratch.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(scratch))
    assert hermes_constants.get_default_hermes_root() == scratch
    # ...and the board follow it instead of the live root.
    assert kb.kanban_home() == scratch


def test_conftest_fixture_proved_this_test_hermetic(kanban_home):
    """The autouse fixture asserts the resolved DB is not the operator's board.

    Compared lexically against the unresolved live path on purpose: proving
    isolation must never stat ``~/.hermes/kanban.db`` (tests/home_io_guard).
    """
    resolved = Path(kb.kanban_db_path()).expanduser()
    real_root = Path(os.path.expanduser("~")) / ".hermes"
    assert not kti.is_production_board_path(resolved, real_root)
    assert str(resolved).startswith(str(Path(os.environ["HERMES_KANBAN_HOME"])))
