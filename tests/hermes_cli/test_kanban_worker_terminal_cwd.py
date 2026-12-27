"""Tests: kanban workers pin TERMINAL_CWD to the task workspace.

Regression coverage for #34619 and #41312 (same root cause): ``_default_spawn``
launched the worker subprocess with ``cwd=workspace`` and set
``HERMES_KANBAN_WORKSPACE``, but did NOT set ``TERMINAL_CWD``. Because
``TERMINAL_CWD`` takes precedence over the process cwd in both
``tools/builtin/files/tool.py::_resolve_base_dir`` (relative ``write_file`` paths) and
``agent_init``'s context-file loader (``AGENTS.md`` discovery), workers inherited
the dispatching gateway's cwd — relative writes landed in the gateway user's
home (#41312) and the wrong profile's ``AGENTS.md`` was loaded (#34619).
Pinning ``TERMINAL_CWD`` to the workspace fixes both.

Also covers the gateway-bound worker path: the policy build freezes the workspace into
the terminal policy (``cwd_explicit``), ``bind_worker_context`` exports ``TERMINAL_CWD``,
and under ``policy_scope`` an ssh worker resolves the shadow workspace and maps it to the
remote workspace root (``HERMES_KANBAN_WORKSPACE`` export inside the remote shell).
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

_REMOTE_ROOT = "/srv/hermes-work/kanban"


def _make_task(kb, *, assignee: str = "w"):
    return kb.Task(
        id="t_cwd",
        title="cwd pin",
        body=None,
        assignee=assignee,
        status="running",
        priority=0,
        created_by="test",
        created_at=1,
        started_at=None,
        completed_at=None,
        workspace_kind="dir",
        workspace_path=None,
        claim_lock="lock",
        claim_expires=None,
        tenant=None,
        current_run_id=1,
    )


def _capture_spawn_env(kb, monkeypatch, workspace: str) -> dict:
    from hermes_cli import kanban_db_dispatch as kbd

    captured: dict = {}

    class FakeProc:
        pid = 4242

    def fake_popen(cmd, *args, **kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(kwargs.get("env") or {})
        captured["cwd"] = kwargs.get("cwd")
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    kbd._default_spawn(_make_task(kb), workspace)
    return captured


def test_terminal_cwd_pinned_to_workspace(monkeypatch, tmp_path):
    """A real, absolute workspace dir is pinned as TERMINAL_CWD."""
    root = tmp_path / ".hermes"
    (root / "profiles" / "w").mkdir(parents=True)
    (root / "profiles" / "w" / "config.yaml").write_text("toolsets:\n  - kanban\n", encoding="utf-8")
    root.joinpath("config.yaml").write_text("toolsets:\n  - kanban\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))

    from hermes_cli import kanban_db as kb

    workspace = tmp_path / "ws"
    workspace.mkdir()

    captured = _capture_spawn_env(kb, monkeypatch, str(workspace))

    assert captured["env"]["TERMINAL_CWD"] == str(workspace)
    # The subprocess cwd and TERMINAL_CWD must agree — both anchor the workspace.
    assert captured["cwd"] == str(workspace)
    assert captured["env"]["HERMES_KANBAN_WORKSPACE"] == str(workspace)


def _ssh_profile_yaml(remote_root: str = _REMOTE_ROOT) -> str:
    return (
        "terminal:\n"
        "  backend: ssh\n"
        "  ssh_host: 127.0.0.1\n"
        "  ssh_port: 22222\n"
        "  ssh_user: hermes-runner\n"
        "  ssh_key: /home/juozas/.ssh/acer_worker\n"
        "  ssh_sync_files: false\n"
        "  ssh_passthrough_env: false\n"
        f"  ssh_remote_workspace_root: {remote_root}\n"
        "  ssh_unreachable_fallback: local\n"
    )


@pytest.fixture(autouse=True)
def _no_acer_run_binary(monkeypatch):
    """This file exercises the Stage-2 SSH path only; keep the Acer preflight out of it.

    ``acer-worker`` points at the Acer bridge endpoint, so a host with ``acer-run`` installed
    would otherwise run the availability gate (and its fallback) before the SSH preflight.
    """
    from hermes_cli import kanban_acer_preflight as acer

    monkeypatch.setattr(acer, "find_acer_run", lambda: None)


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / "kanban-home"))
    kb.init_db()
    return home


def _write_ssh_profile(home: Path, name: str = "acer-worker") -> Path:
    profile = home / "profiles" / name
    profile.mkdir(parents=True, exist_ok=True)
    (profile / "config.yaml").write_text(_ssh_profile_yaml(), encoding="utf-8")
    return profile


def _claim_and_build_gateway_policy(monkeypatch, profile: Path):
    """Claim an ``acer-worker`` card through the dispatcher, then build the owner's real policy
    under that profile's runtime scope (as the multiplexed gateway's RPC dispatch does)."""
    from agent.runtime_scope import bind_profile_scope
    from gateway import session_kanban
    from gateway.session_contract import SessionActor
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    from hermes_cli import kanban_ssh_preflight as preflight

    monkeypatch.setattr(preflight.subprocess, "run",
                        lambda argv, **_kw: subprocess.CompletedProcess(argv, 0, "ACER_SSH_OK\n", ""))
    monkeypatch.setattr(preflight.shutil, "which", lambda _name: "/usr/bin/ssh")
    monkeypatch.setattr(kbd, "_default_spawn", lambda task, workspace, *, board=None: 4242)
    board = kb.get_current_board()
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="cwd card", assignee="acer-worker")
        kbd.dispatch_once(conn, board=board)
        task = kb.get_task(conn, tid)
    actor = SessionActor("owner", str(profile), frozenset({"session:create"}), "transport")
    connection = SimpleNamespace(
        authority=SimpleNamespace(profile_id=str(profile)), actor=actor, native_owner=True)
    params = dict(board=board, task_id=tid, run_id=task.current_run_id, claim_lock=task.claim_lock)
    config = {"model": {"default": "loop-model", "provider": "custom"},
              "platform_toolsets": {"cli": ["terminal"]}}
    with bind_profile_scope(profile, hydrate_secrets=False):
        policy, _ = session_kanban.build_kanban_policy(connection, params, config)
    return tid, policy


def test_gateway_bound_policy_freezes_terminal_cwd_for_ssh(kanban_home, all_assignees_spawnable, monkeypatch):
    """The frozen terminal policy of an ssh worker carries the shadow workspace: without it the
    managed worker's ``policy_scope`` resolves TERMINAL_CWD to the ssh default ``~`` and ignores
    ``os.environ``."""
    from hermes_cli import kanban_db as kb

    profile = _write_ssh_profile(kanban_home)
    tid, policy = _claim_and_build_gateway_policy(monkeypatch, profile)
    workspace = str(kb.workspaces_root(board=kb.get_current_board()) / tid)

    terminal = json.loads(policy.terminal_json)
    assert terminal["TERMINAL_ENV"] == "ssh"
    assert terminal["TERMINAL_CWD"] == workspace
    assert terminal["TERMINAL_SSH_REMOTE_WORKSPACE_ROOT"] == _REMOTE_ROOT


def test_gateway_bound_worker_binds_terminal_cwd_and_maps_ssh_workspace(
        kanban_home, all_assignees_spawnable, monkeypatch, tmp_path):
    """Gateway-bound worker: bind exports TERMINAL_CWD; inside the turn's ``policy_scope`` the
    ssh terminal config resolves the shadow workspace and maps it to the remote workspace root,
    including the remote-shell ``HERMES_KANBAN_WORKSPACE`` export."""
    from dataclasses import asdict
    from gateway import session_kanban
    from gateway.session_policy import policy_scope, restore_policy
    from hermes_cli import kanban_db as kb
    from terminal_backends import ssh as ssh_env
    from terminal_backends.config import coerce_ssh_remote_cwd, ssh_remote_workspace_from_env
    from tools.terminal_tool import _get_env_config, _resolve_config_cwd

    profile = _write_ssh_profile(kanban_home)
    tid, policy = _claim_and_build_gateway_policy(monkeypatch, profile)
    board = kb.get_current_board()
    workspace = str(kb.workspaces_root(board=board) / tid)
    remote = f"{_REMOTE_ROOT}/{tid}"

    monkeypatch.setattr(session_kanban, "_watch_submitter", lambda *a, **k: None)
    monkeypatch.chdir(workspace)
    frame = {"policy": {"source": "kanban", "kanban_json": policy.kanban_json}}
    with patch.dict(os.environ):
        os.environ.pop("TERMINAL_CWD", None)
        session_kanban.bind_worker_context(frame)
        assert os.environ["TERMINAL_CWD"] == workspace
        assert os.environ["HERMES_KANBAN_WORKSPACE"] == workspace
        assert os.environ["HERMES_KANBAN_WORKSPACES_ROOT"] == str(kb.workspaces_root(board=board))
        with policy_scope(restore_policy(asdict(policy)), home=str(profile)):
            config = _get_env_config()
            assert config["env_type"] == "ssh"
            assert config["ssh_remote_workspace_root"] == _REMOTE_ROOT
            assert config["ssh_sync_files"] is False
            assert config["cwd"] == workspace
            assert _resolve_config_cwd("ssh", False) == (workspace, None)
            assert coerce_ssh_remote_cwd(config["cwd"], "ssh") == remote
            assert ssh_remote_workspace_from_env(config["cwd"]) == remote

            # The real SSHEnvironment construction path (transport mocked): cwd coerces to the
            # mapped path and ``_run_bash`` prepends the mapped HERMES_KANBAN_WORKSPACE export.
            monkeypatch.setattr(ssh_env.tempfile, "gettempdir", lambda: str(tmp_path))
            monkeypatch.setattr(ssh_env.shutil, "which", lambda _name: "/usr/bin/ssh")
            for name, hook in {
                "_establish_connection": lambda self: None,
                "_detect_remote_home": lambda self: "/home/hermes-runner",
                "init_session": lambda self: None,
                "_run_ssh": lambda self, command, timeout: subprocess.CompletedProcess([], 0, "", ""),
            }.items():
                monkeypatch.setattr(ssh_env.SSHEnvironment, name, hook)
            captured: dict = {}

            def fake_popen(argv, stdin_data=None, **kwargs):
                captured["argv"] = list(argv)
                return MagicMock()

            monkeypatch.setattr(ssh_env, "_popen_bash", fake_popen)
            env = ssh_env.SSHEnvironment(
                host="127.0.0.1", user="hermes-runner", port=22222, cwd=config["cwd"],
                sync_files=config["ssh_sync_files"], passthrough_env=False,
                remote_workspace_root=config["ssh_remote_workspace_root"])
            assert env.cwd == remote
            assert env._remote_workspace_export == remote
            env._run_bash("pwd")
            script = shlex.split(captured["argv"][-1])[0]
            export_line = f"export HERMES_KANBAN_WORKSPACE={remote}"
            assert export_line in script
            assert script.index(export_line) < script.index("pwd")


def test_terminal_cwd_survives_config_bridge_for_ssh_profile(tmp_path, monkeypatch):
    """When the process-env bridge runs unscoped, an ssh profile without an explicit
    ``terminal.cwd`` leaves an exported TERMINAL_CWD intact (it is bridgeable precedence: only
    an explicit config key would override it)."""
    from tools import terminal_tool

    home = tmp_path / ".hermes" / "profiles" / "acer-worker"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(_ssh_profile_yaml(), encoding="utf-8")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_CWD", str(workspace))
    monkeypatch.delenv("TERMINAL_ENV", raising=False)
    monkeypatch.delenv("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT", raising=False)
    monkeypatch.setattr(terminal_tool, "_terminal_config_bridge_attempted", False)

    terminal_tool._ensure_terminal_env_bridged()

    assert os.environ["TERMINAL_CWD"] == str(workspace)
    assert os.environ["TERMINAL_ENV"] == "ssh"
    assert os.environ["TERMINAL_SSH_REMOTE_WORKSPACE_ROOT"] == _REMOTE_ROOT
    assert os.environ["TERMINAL_SSH_SYNC_FILES"].lower() == "false"
    assert os.environ["TERMINAL_SSH_PASSTHROUGH_ENV"].lower() == "false"


