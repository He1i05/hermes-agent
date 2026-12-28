"""Stage 2 SSH preflight: classification, mkdir probe and dispatcher fallback/refusal wiring."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_ssh_preflight as preflight
from hermes_cli.kanban_ssh_preflight import classify_ssh_failure, run_ssh_preflight

_REMOTE_ROOT = "/srv/hermes-work/kanban"


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / "kanban-home"))
    kb.init_db()
    return home


def _write_profile(home: Path, name: str, terminal: dict[str, str]) -> Path:
    pdir = home / "profiles" / name
    pdir.mkdir(parents=True, exist_ok=True)
    lines = ["terminal:"] + [f"  {key}: {value}" for key, value in terminal.items()]
    (pdir / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pdir


def _ssh_terminal(**overrides: str) -> dict[str, str]:
    terminal = {
        "backend": "ssh",
        "ssh_host": "127.0.0.1",
        "ssh_port": "22222",
        "ssh_user": "hermes-runner",
        "ssh_key": "/home/juozas/.ssh/acer_worker",
        "ssh_sync_files": "false",
        "ssh_passthrough_env": "false",
        "ssh_remote_workspace_root": _REMOTE_ROOT,
        "ssh_unreachable_fallback": "local",
    }
    terminal.update(overrides)
    return terminal


def _fake_run(returncode: int = 0, stdout: str = "", stderr: str = "", calls: list | None = None):
    def _run(argv, **kwargs):
        if calls is not None:
            calls.append(list(argv))
        return subprocess.CompletedProcess(argv, returncode, stdout, stderr)

    return _run


def _events(conn, task_id: str, kind: str) -> list[dict]:
    rows = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
        (task_id, kind),
    ).fetchall()
    return [json.loads(row["payload"]) for row in rows]


def _event_run_ids(conn, task_id: str, kind: str) -> list:
    return [row[0] for row in conn.execute(
        "SELECT run_id FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id", (task_id, kind),
    ).fetchall()]


@pytest.fixture(autouse=True)
def _no_acer_run_binary(monkeypatch):
    """This file exercises the Stage-2 SSH path only; keep the Acer preflight out of it."""
    from hermes_cli import kanban_acer_preflight as acer

    monkeypatch.setattr(acer, "find_acer_run", lambda: None)


@pytest.fixture
def fake_ssh_binary(monkeypatch):
    monkeypatch.setattr(preflight.shutil, "which", lambda _name: "/usr/bin/ssh")


def test_classify_unreachable_vs_refused():
    assert classify_ssh_failure(
        255, "", "ssh: connect to host 127.0.0.1 port 22222: Connection refused",
    )[0] == "unreachable"
    assert classify_ssh_failure(
        255, "", "ssh: connect to host acer port 22: Connection timed out",
    )[0] == "unreachable"
    assert classify_ssh_failure(255, "", "ssh: Could not resolve hostname acer: Name or service not known")[0] == "unreachable"
    assert classify_ssh_failure(255, "", "", timed_out=True)[0] == "unreachable"
    assert classify_ssh_failure(255, "", "Permission denied (publickey).")[0] == "refused"
    assert classify_ssh_failure(255, "", "mkdir: cannot create directory '/srv': Permission denied")[0] == "refused"
    assert classify_ssh_failure(1, "", "This account is currently not available.")[0] == "refused"


def test_preflight_ok_runs_mkdir(kanban_home, monkeypatch, fake_ssh_binary):
    profile = _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    workspace = kb.workspaces_root() / "t_abc"
    workspace.mkdir(parents=True)
    calls: list[list[str]] = []
    monkeypatch.setattr(preflight.subprocess, "run", _fake_run(0, "ACER_SSH_OK\n", "", calls))

    result = run_ssh_preflight(profile, workspace=str(workspace))

    assert result is not None
    assert result.status == "ok"
    assert result.remote_workspace == f"{_REMOTE_ROOT}/t_abc"
    assert len(calls) == 1
    argv = calls[0]
    assert "-p" in argv and argv[argv.index("-p") + 1] == "22222"
    assert "-i" in argv and argv[argv.index("-i") + 1] == "/home/juozas/.ssh/acer_worker"
    assert argv[argv.index("--") + 1] == "hermes-runner@127.0.0.1"
    assert argv[-1] == f"printf ACER_SSH_OK && mkdir -p -- {_REMOTE_ROOT}/t_abc"


def test_preflight_unreachable_and_refused(kanban_home, monkeypatch, fake_ssh_binary):
    profile = _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    workspace = kb.workspaces_root() / "t_down"
    workspace.mkdir(parents=True)

    monkeypatch.setattr(preflight.subprocess, "run",
                        _fake_run(255, "", "ssh: connect to host 127.0.0.1 port 22222: Connection refused"))
    down = run_ssh_preflight(profile, workspace=str(workspace))
    assert down is not None and down.status == "unreachable" and down.fallback == "local"

    monkeypatch.setattr(preflight.subprocess, "run", _fake_run(255, "", "Permission denied (publickey)."))
    refused = run_ssh_preflight(profile, workspace=str(workspace))
    assert refused is not None and refused.status == "refused"


def test_preflight_skips_unreadable_or_unavailable_profile_policy(kanban_home, monkeypatch, fake_ssh_binary):
    """A profile whose policy cannot be read/parsed is left to the owner (no ssh refusal), and a
    config-plane outage (``ConfigBackendUnavailable``, a ``SystemExit``) never escapes the preflight."""
    profile = _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    workspace = kb.workspaces_root() / "t_unreadable"
    workspace.mkdir(parents=True)
    (profile / "config.yaml").write_text("terminal: [unclosed\n", encoding="utf-8")
    assert run_ssh_preflight(profile, workspace=str(workspace)) is None

    from hermes_cli import config_backend
    from hermes_cli.config_backend import ConfigBackendUnavailable

    class PlaneDown:
        def __getattr__(self, name):
            def boom(*_args, **_kwargs):
                raise ConfigBackendUnavailable("config plane unreachable")
            return boom

    monkeypatch.setattr(config_backend, "get_config_backend", PlaneDown)
    assert run_ssh_preflight(profile, workspace=str(workspace)) is None


def test_preflight_non_ssh_or_no_root_is_none(kanban_home, monkeypatch):
    local = _write_profile(kanban_home, "local-prof", {"backend": "local"})
    workspace = kb.workspaces_root() / "t_local"
    workspace.mkdir(parents=True)
    assert run_ssh_preflight(local, workspace=str(workspace)) is None

    no_root = _write_profile(kanban_home, "ssh-noroot", _ssh_terminal(ssh_remote_workspace_root=""))
    assert run_ssh_preflight(no_root, workspace=str(workspace)) is None


def _task_for_assignee(conn, assignee: str) -> str:
    return kb.create_task(conn, title="card", assignee=assignee)


def test_dispatch_fallback_spawns_and_records_run_scoped_event(kanban_home, all_assignees_spawnable, monkeypatch):
    _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    calls: list[list[str]] = []
    monkeypatch.setattr(preflight.subprocess, "run",
                        _fake_run(255, "", "ssh: connect to host 127.0.0.1 port 22222: Connection refused", calls))
    monkeypatch.setattr(preflight.shutil, "which", lambda _name: "/usr/bin/ssh")
    spawned: list[tuple] = []

    def fake_spawn(task, workspace, *, board=None):
        spawned.append((task.id, workspace))
        return 4242

    monkeypatch.setattr(kbd, "_default_spawn", fake_spawn)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        res = kbd.dispatch_once(conn)

        expected_workspace = str(kb.workspaces_root() / tid)
        assert spawned == [(tid, expected_workspace)]
        assert tid in [item[0] for item in res.spawned]
        fallback_events = _events(conn, tid, "ssh_fallback_local")
        assert len(fallback_events) == 1
        assert fallback_events[0]["backend"] == "local"
        assert fallback_events[0]["remote_workspace"] == f"{_REMOTE_ROOT}/{tid}"
        assert "Connection refused" in fallback_events[0]["reason"]
        assert len(calls) == 1
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "running"
        assert _event_run_ids(conn, tid, "ssh_fallback_local") == [task.current_run_id]


def test_non_ssh_profile_no_preflight(kanban_home, all_assignees_spawnable, monkeypatch):
    _write_profile(kanban_home, "plain-worker", {"backend": "local"})
    ssh_calls: list[list[str]] = []

    def fail_run(argv, **_kwargs):
        ssh_calls.append(list(argv))
        raise AssertionError("non-ssh profile must not run an ssh preflight")

    monkeypatch.setattr(preflight.subprocess, "run", fail_run)
    spawned: list[tuple] = []

    def fake_spawn(task, workspace, *, board=None):
        spawned.append((task.id, workspace))
        return 4242

    monkeypatch.setattr(kbd, "_default_spawn", fake_spawn)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "plain-worker")
        res = kbd.dispatch_once(conn)

        assert ssh_calls == []
        assert spawned == [(tid, str(kb.workspaces_root() / tid))]
        assert tid in [item[0] for item in res.spawned]
        assert _events(conn, tid, "ssh_fallback_local") == []
        assert _events(conn, tid, "spawn_failed") == []


def _claim_and_build_policy(monkeypatch, profile_home: Path, assignee: str, board: str):
    """Claim *assignee*'s card through the dispatcher, then the owner's real policy for it."""
    from types import SimpleNamespace
    from gateway import session_kanban
    from gateway.session_contract import SessionActor

    def fake_spawn(task, workspace, *, board=None):
        return 4242

    monkeypatch.setattr(kbd, "_default_spawn", fake_spawn)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, assignee)
        kbd.dispatch_once(conn, board=board)
        task = kb.get_task(conn, tid)
    actor = SessionActor("owner", str(profile_home), frozenset({"session:create"}), "transport")
    connection = SimpleNamespace(
        authority=SimpleNamespace(profile_id=str(profile_home)), actor=actor, native_owner=True,
    )
    params = dict(board=board, task_id=tid, run_id=task.current_run_id, claim_lock=task.claim_lock)
    config = {"model": {"default": "loop-model", "provider": "custom"},
              "platform_toolsets": {"cli": ["terminal"]}}
    policy, _ = session_kanban.build_kanban_policy(connection, params, config)
    return tid, policy


def _bind_in_ssh_env(monkeypatch, policy, workspace: str):
    """Run the worker's real ``bind_worker_context`` with an ssh profile env; return ``_get_env_config``."""
    import os
    from unittest.mock import patch
    from gateway import session_kanban
    from tools.terminal_tool import _get_env_config

    monkeypatch.setattr(session_kanban, "_watch_submitter", lambda *a, **k: None)
    monkeypatch.chdir(workspace)
    frame = {"policy": {"source": "kanban", "kanban_json": policy.kanban_json}}
    with patch.dict(os.environ):
        os.environ.update({
            "TERMINAL_ENV": "ssh",
            "TERMINAL_SSH_HOST": "127.0.0.1",
            "TERMINAL_SSH_USER": "hermes-runner",
            "TERMINAL_SSH_SYNC_FILES": "false",
            "TERMINAL_SSH_REMOTE_WORKSPACE_ROOT": _REMOTE_ROOT,
            "TERMINAL_CWD": workspace,
        })
        os.environ.pop("HERMES_KANBAN_FALLBACK_BACKEND", None)
        os.environ.pop("HERMES_KANBAN_SSH_FALLBACK", None)
        session_kanban.bind_worker_context(frame)
        bound = {key: os.environ.get(key) for key in (
            "HERMES_KANBAN_FALLBACK_BACKEND", "HERMES_KANBAN_WORKSPACE", "HERMES_PROFILE")}
        config = _get_env_config()
    return bound, config


def test_fallback_event_reaches_bound_worker_env(kanban_home, all_assignees_spawnable, monkeypatch):
    """Unreachable-ssh fallback crosses the client -> owner -> worker seam:
    run-scoped ``ssh_fallback_local`` event -> ``build_kanban_policy`` context ->
    ``bind_worker_context`` env -> ``_get_env_config()['env_type'] == 'local'``."""
    profile = _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    monkeypatch.setattr(preflight.subprocess, "run",
                        _fake_run(255, "", "ssh: connect to host 127.0.0.1 port 22222: Connection refused"))
    monkeypatch.setattr(preflight.shutil, "which", lambda _name: "/usr/bin/ssh")
    board = kb.get_current_board()

    tid, policy = _claim_and_build_policy(monkeypatch, profile, "acer-worker", board)

    context = json.loads(policy.kanban_json)
    assert context["fallback_backend"] == "local"
    workspace = str(kb.workspaces_root(board=board) / tid)
    bound, config = _bind_in_ssh_env(monkeypatch, policy, workspace)
    assert bound["HERMES_KANBAN_FALLBACK_BACKEND"] == "local"
    assert bound["HERMES_KANBAN_WORKSPACE"] == workspace
    assert bound["HERMES_PROFILE"] == "acer-worker"
    assert config["env_type"] == "local"
    assert config["cwd"] == workspace


def test_no_fallback_event_leaves_bound_worker_on_ssh(kanban_home, all_assignees_spawnable, monkeypatch):
    """Negative control: without the run-scoped event the bound worker keeps its ssh backend."""
    profile = _write_profile(kanban_home, "plain-worker", {"backend": "local"})
    board = kb.get_current_board()

    tid, policy = _claim_and_build_policy(monkeypatch, profile, "plain-worker", board)

    assert "fallback_backend" not in json.loads(policy.kanban_json)
    workspace = str(kb.workspaces_root(board=board) / tid)
    bound, config = _bind_in_ssh_env(monkeypatch, policy, workspace)
    assert bound["HERMES_KANBAN_FALLBACK_BACKEND"] is None
    assert config["env_type"] == "ssh"


def test_dispatch_unreachable_no_fallback_fails_spawn(kanban_home, all_assignees_spawnable, monkeypatch):
    _write_profile(kanban_home, "acer-worker", _ssh_terminal(ssh_unreachable_fallback=""))
    monkeypatch.setattr(preflight.subprocess, "run",
                        _fake_run(255, "", "ssh: connect to host 127.0.0.1 port 22222: Connection refused"))
    monkeypatch.setattr(preflight.shutil, "which", lambda _name: "/usr/bin/ssh")
    spawn = SimpleNamespace(called=False)

    def forbidden_spawn(*_args, **_kwargs):
        spawn.called = True
        return 4242

    monkeypatch.setattr(kbd, "_default_spawn", forbidden_spawn)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        res = kbd.dispatch_once(conn)

        assert spawn.called is False
        assert res.spawned == []
        assert _events(conn, tid, "ssh_fallback_local") == []
        failed = _events(conn, tid, "spawn_failed")
        assert len(failed) == 1 and "ssh preflight:" in failed[0]["error"]
        row = conn.execute(
            "SELECT status, consecutive_failures FROM tasks WHERE id = ?", (tid,),
        ).fetchone()
        assert row["status"] == "ready"
        assert row["consecutive_failures"] == 1


def test_dispatch_refused_never_falls_back(kanban_home, all_assignees_spawnable, monkeypatch):
    _write_profile(kanban_home, "acer-worker", _ssh_terminal(ssh_unreachable_fallback="local"))
    monkeypatch.setattr(preflight.subprocess, "run", _fake_run(255, "", "Permission denied (publickey)."))
    monkeypatch.setattr(preflight.shutil, "which", lambda _name: "/usr/bin/ssh")
    spawned: list[tuple] = []

    def fake_spawn(*args, **kwargs):
        spawned.append((args, kwargs))
        return 4242

    monkeypatch.setattr(kbd, "_default_spawn", fake_spawn)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        res = kbd.dispatch_once(conn)

        assert spawned == []
        assert res.spawned == []
        assert _events(conn, tid, "ssh_fallback_local") == []
        failed = _events(conn, tid, "spawn_failed")
        assert len(failed) == 1 and "Permission denied" in failed[0]["error"]
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready"


def test_preflight_settings_override_pins_endpoint(kanban_home, monkeypatch, fake_ssh_binary):
    """Stage 4: overflow preflight resolves the endpoint by overriding host/port only.

    The profile stays the single credential source (user/key/root); the default path is unchanged.
    """
    import dataclasses

    profile = _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    workspace = kb.workspaces_root() / "t_lan"
    workspace.mkdir(parents=True)
    calls: list[list[str]] = []
    monkeypatch.setattr(preflight.subprocess, "run", _fake_run(0, "ACER_SSH_OK\n", "", calls))

    base = run_ssh_preflight(profile, workspace=str(workspace))
    assert base is not None and base.status == "ok"
    assert calls[0][calls[0].index("--") + 1] == "hermes-runner@127.0.0.1"
    assert "ConnectTimeout=10" in calls[0]

    settings = preflight.ssh_profile_settings(profile)
    override = dataclasses.replace(settings, host="192.168.8.231", port=22)
    lan = run_ssh_preflight(
        profile, workspace=str(workspace), settings_override=override, connect_timeout=2.0,
    )
    assert lan is not None and lan.status == "ok"
    argv = calls[-1]
    assert argv[argv.index("--") + 1] == "hermes-runner@192.168.8.231"
    assert "-p" not in argv  # port 22 is the ssh default
    assert "ConnectTimeout=2" in argv
    assert argv[argv.index("-i") + 1] == settings.key


def test_ssh_preflight_gate_skipped_for_overflow_routed(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """A routed row already passed its own preflight: the generic gate must not run or fall back."""
    _write_profile(kanban_home, "acer-worker", _ssh_terminal(ssh_unreachable_fallback="local"))
    calls: list[list[str]] = []
    monkeypatch.setattr(
        preflight.subprocess, "run",
        _fake_run(255, "", "ssh: connect to host 127.0.0.1 port 22222: Connection refused", calls),
    )
    monkeypatch.setattr(preflight.shutil, "which", lambda _name: "/usr/bin/ssh")
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        assert kb.claim_task(conn, tid) is not None
        task = kb.get_task(conn, tid)
        workspace = kb.workspaces_root() / tid
        workspace.mkdir(parents=True)
        result = kbd.DispatchResult()
        assert preflight.ssh_preflight_gate(
            conn, task, workspace, result, failure_limit=3, overflow_routed=True,
        ) is True
        assert calls == []
        assert _events(conn, tid, "ssh_fallback_local") == []
        assert _events(conn, tid, "spawn_failed") == []

