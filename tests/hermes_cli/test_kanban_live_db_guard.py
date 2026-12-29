"""Live-board test-isolation guard (hermes_cli.kanban_test_isolation).

Failing case for the 2026-12-06 incident: a pytest process that inherits the
dispatcher's ``HERMES_KANBAN_DB`` pin used to resolve (and write) the operator's
board no matter what ``HERMES_HOME`` said; a "temp" home under ``~/.hermes`` used
to collapse back to it. Both now fail closed.

Positive control: a plain hermetic board (temp home outside the Hermes root) still
opens and writes, and the documented escape hatch still works.
"""

from __future__ import annotations

import json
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


def test_attempt_marker_alone_arms_the_guard(fake_production_root, kanban_home, monkeypatch):
    """A child that rebuilt its env from an allowlist keeps ``HERMES_TEST_ATTEMPT`` (its value
    is the attempt root; the tui-strict ``HERMES_TEST_ISOLATION`` is deliberately not carried).
    Orphaned away from every pytest ancestor it must still refuse the production board."""
    for name in ("PYTEST_CURRENT_TEST", "PYTEST_VERSION", "HERMES_TEST_ISOLATION", kti.KANBAN_GUARD_BYPASS_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(kti, "_ANCESTRY", False)
    monkeypatch.setenv(kti.TEST_ATTEMPT_MARKER_ENV, str(Path(os.environ["HERMES_KANBAN_HOME"])))
    live = fake_production_root / "kanban.db"
    with pytest.raises(kti.KanbanLiveBoardRefused, match="production kanban DB"):
        kti.assert_isolated_db_path(live, op="test")
    assert not live.exists(), "the guard must refuse BEFORE any file is created"


@pytest.mark.platforms("posix")  # reparented child + psutil ancestor walk
def test_orphaned_child_rebuilt_env_refuses_the_pinned_production_board(tmp_path, monkeypatch):
    """The real leak shape: a child spawned with ``hermes_child_env`` (rebuilt from an
    allowlist: no ``PYTEST_*``, no ``HERMES_TEST_ISOLATION``) whose launcher has exited, so the
    psutil ancestry answer is "no pytest" as well. The carried attempt marker must still make
    the resolver refuse a pinned production board before any file is created."""
    import subprocess
    import sys
    import textwrap

    from tests.fixtures.child_env import hermes_child_env
    from tests.waiting import wait_until

    repo = Path(__file__).resolve().parents[2]
    prod_root = tmp_path / "prod-hermes"
    prod_root.mkdir()
    out = tmp_path / "probe.json"
    probe = tmp_path / "probe.py"
    probe.write_text(textwrap.dedent("""
        import json, os, sys, time
        from pathlib import Path

        launcher, out = int(sys.argv[1]), Path(sys.argv[2])
        while os.getppid() == launcher:  # wait until reparented: no pytest ancestor left
            time.sleep(0.01)
        sys.path.insert(0, os.environ["PROBE_REPO"])
        from hermes_cli import kanban_db as kb
        from hermes_cli import kanban_test_isolation as kti

        kti._EXTRA_DENY_ROOTS = (Path(os.environ["PROBE_ROOT"]),)
        refused = False
        try:
            kb.kanban_db_path()
        except kti.KanbanLiveBoardRefused:
            refused = True
        out.write_text(json.dumps({"refused": refused, "marker": os.environ.get("HERMES_TEST_ATTEMPT")}),
                       encoding="utf-8")
    """), encoding="utf-8")
    launcher = tmp_path / "launcher.py"
    launcher.write_text(textwrap.dedent("""
        import os, subprocess, sys
        subprocess.Popen([sys.executable, sys.argv[1], str(os.getpid()), sys.argv[2]])
    """), encoding="utf-8")
    monkeypatch.delenv(kti.TEST_ISOLATION_MARKER_ENV, raising=False)
    monkeypatch.delenv(kti.KANBAN_GUARD_BYPASS_ENV, raising=False)
    monkeypatch.setenv(kti.TEST_ATTEMPT_MARKER_ENV, str(tmp_path / "attempt"))
    env = hermes_child_env(("PATH", "LANG", "TZ"), PYTHONPATH=str(repo),
                           HOME=str(tmp_path / "fake-home"), HERMES_HOME=str(tmp_path / "fake-home" / ".hermes"),
                           HERMES_KANBAN_DB=str(prod_root / "kanban.db"),
                           PROBE_REPO=str(repo), PROBE_ROOT=str(prod_root))
    subprocess.run([sys.executable, str(launcher), str(probe), str(out)], env=env, timeout=60, check=True)
    wait_until(out.exists, timeout=60, what="the orphaned probe's verdict")
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["refused"] is True, result
    assert not (prod_root / "kanban.db").exists()


def test_without_marker_or_ancestry_the_guard_stands_aside(monkeypatch):
    """Positive control: the marker is what arms the guard for a marker-carrying child; a real
    non-test process (no PYTEST_*, no marker, no pytest ancestor) is unaffected."""
    for name in ("PYTEST_CURRENT_TEST", "PYTEST_VERSION", "HERMES_TEST_ISOLATION", kti.TEST_ATTEMPT_MARKER_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(kti, "_ANCESTRY", False)
    assert kti.in_test_context() is False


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
