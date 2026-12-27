"""Per-profile cap overrides: reversible capacity adjustment without rerouting.

The audit found builder saturated at ``max_in_progress_per_profile: 2`` while
scout sat idle; the dispatcher warned "stuck". The safe fix is a cap-only
override map (``kanban.max_in_progress_per_profile_overrides``) rather than
routing builder code cards to a read-only research profile.
"""

from __future__ import annotations

import os
import tempfile

import pytest


@pytest.fixture()
def isolated_kanban_home(monkeypatch):
    home = tempfile.mkdtemp(prefix="kanban_profile_override_test_")
    for profile in ("builder", "scout", "default"):
        path = os.path.join(home, "profiles", profile)
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "config.yaml"), "w", encoding="utf-8") as fh:
            fh.write("{}\n")  # identity marker so the profile is spawnable
    monkeypatch.setenv("HERMES_HOME", home)
    from hermes_cli import kanban_db

    yield kanban_db


def _fake_spawn(*args, **kwargs):
    return 12345


def _spawn_assignees(result, tasks_by_title):
    return sorted(tasks_by_title[task_id] for task_id, *_ in result.spawned)


def _seed(conn, kb):
    kb.create_board(slug="default", name="Test")
    tasks = {}
    for index in range(4):
        tasks[kb.create_task(conn, title=f"builder-{index}", assignee="builder")] = "builder"
    for index in range(2):
        tasks[kb.create_task(conn, title=f"scout-{index}", assignee="scout")] = "scout"
    return tasks


def test_base_per_profile_cap_still_limits_builder_and_scout(isolated_kanban_home):
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    with kbc.connect_closing() as conn:
        tasks = _seed(conn, kb)
        res = kbd.dispatch_once(
            conn,
            spawn_fn=_fake_spawn,
            dry_run=True,
            max_in_progress_per_profile=2,
        )

    assert _spawn_assignees(res, tasks).count("builder") == 2
    assert _spawn_assignees(res, tasks).count("scout") == 2
    builder_deferred = [entry for entry in res.skipped_per_profile_capped if entry[1] == "builder"]
    assert len(builder_deferred) == 2
    assert all(entry[2] == 2 for entry in builder_deferred)
    assert res.skipped_per_profile_limits == {"builder": 2}


def test_builder_override_raises_only_builder_cap_and_never_reroutes(isolated_kanban_home):
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    with kbc.connect_closing() as conn:
        tasks = _seed(conn, kb)
        res = kbd.dispatch_once(
            conn,
            spawn_fn=_fake_spawn,
            dry_run=True,
            max_in_progress_per_profile=2,
            max_in_progress_per_profile_overrides={"builder": 3},
        )

    assignees = _spawn_assignees(res, tasks)
    assert assignees.count("builder") == 3
    assert assignees.count("scout") == 2
    assert "scout" not in {
        tasks[task_id] for task_id, *_ in res.spawned if tasks[task_id] == "builder"
    }
    assert len(res.skipped_per_profile_capped) == 1
    assert res.skipped_per_profile_capped[0][1] == "builder"
    assert res.skipped_per_profile_limits == {"builder": 3}


def test_override_only_config_caps_named_profile_without_global_base(isolated_kanban_home):
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    with kbc.connect_closing() as conn:
        tasks = _seed(conn, kb)
        res = kbd.dispatch_once(
            conn,
            spawn_fn=_fake_spawn,
            dry_run=True,
            max_in_progress_per_profile=None,
            max_in_progress_per_profile_overrides={"builder": 1},
        )

    assert _spawn_assignees(res, tasks).count("builder") == 1
    assert _spawn_assignees(res, tasks).count("scout") == 2
    assert [entry[1] for entry in res.skipped_per_profile_capped] == ["builder"] * 3
    assert res.skipped_per_profile_limits == {"builder": 1}


def test_resolve_dispatch_caps_reads_overrides_from_config(monkeypatch):
    from hermes_cli import kanban_db_dispatch as kbd

    fake_config = {
        "kanban": {
            "max_in_progress_per_profile": 2,
            "max_in_progress_per_profile_overrides": {"builder": 3, "scout": 1},
        }
    }
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: fake_config)
    caps = kbd.resolve_dispatch_caps()
    assert caps["max_in_progress_per_profile"] == 2
    assert caps["max_in_progress_per_profile_overrides"] == {"builder": 3, "scout": 1}


def test_invalid_override_config_is_ignored_not_partially_applied(monkeypatch):
    from hermes_cli import kanban_db_dispatch as kbd

    fake_config = {
        "kanban": {
            "max_in_progress_per_profile": 2,
            "max_in_progress_per_profile_overrides": {"builder": "three", "scout": 1},
        }
    }
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: fake_config)
    caps = kbd.resolve_dispatch_caps()
    assert caps["max_in_progress_per_profile"] == 2
    assert caps["max_in_progress_per_profile_overrides"] == {}
