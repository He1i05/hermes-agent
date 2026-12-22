"""Stage 2 SSH worker profile: sync-off, remote workspace mapping and remote command env.

Covers the spec §11.7 matrix rows 1 and 3-8 without a real Acer or network: SSH connection
setup and transport are monkeypatched, and mapping helpers are pure/config-scoped.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path, PurePosixPath
from unittest.mock import MagicMock

import pytest

from terminal_backends import ssh as ssh_env
from terminal_backends.backends import _ssh_pre
from terminal_backends.config import (
    coerce_ssh_remote_cwd,
    map_ssh_remote_workspace,
    ssh_remote_workspace_from_env,
)
from terminal_backends.ssh import SSHEnvironment
from terminal_backends.workspace_paths import _resolve_ssh_path

_REMOTE_ROOT = "/srv/hermes-work/kanban"
_LOCAL_ROOT = "/opt/hermes/kanban/workspaces"


@pytest.fixture
def mapped_env(monkeypatch):
    monkeypatch.setenv("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT", _REMOTE_ROOT)
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", _LOCAL_ROOT)


@pytest.fixture
def fake_ssh_runtime(monkeypatch, tmp_path):
    hooks = {
        "_establish_connection": MagicMock(),
        "_detect_remote_home": MagicMock(return_value="/home/hermes-runner"),
        "_ensure_remote_dirs": MagicMock(),
        "init_session": MagicMock(),
        "_run_ssh": MagicMock(return_value=subprocess.CompletedProcess([], 0, "", "")),
    }
    monkeypatch.setattr(ssh_env.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(ssh_env.shutil, "which", lambda _name: "/usr/bin/ssh")
    for name, hook in hooks.items():
        monkeypatch.setattr(ssh_env.SSHEnvironment, name, hook)
    hooks["sync_factory"] = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(ssh_env, "FileSyncManager", hooks["sync_factory"])
    return hooks


def _capture_run_bash(monkeypatch, env, cmd: str = "echo ok") -> dict:
    captured = {}

    def fake_popen(argv, stdin_data=None, **kwargs):
        captured["cmd"] = argv
        captured["env"] = kwargs.get("env")
        return MagicMock()

    monkeypatch.setattr(ssh_env, "_popen_bash", fake_popen)
    env._run_bash(cmd)
    return captured


def _remote_script(captured: dict) -> str:
    return shlex.split(captured["cmd"][-1])[0]


@pytest.mark.platforms("posix")
def test_sync_off_never_uploads_or_syncs_back(
    monkeypatch, tmp_path, fake_ssh_runtime, mapped_env,
):
    run_ssh = MagicMock(return_value=subprocess.CompletedProcess([], 0, "", ""))
    monkeypatch.setattr(ssh_env.SSHEnvironment, "_run_ssh", run_ssh)
    monkeypatch.setattr(ssh_env, "_popen_bash", MagicMock(return_value=MagicMock()))

    env = SSHEnvironment(
        host="acer", user="hermes-runner", cwd=f"{_LOCAL_ROOT}/t_sync",
        sync_files=False, passthrough_env=False, remote_workspace_root=_REMOTE_ROOT,
    )
    env._before_execute()
    env._run_bash("echo ok")
    env.cleanup()

    assert env._sync_manager is None
    fake_ssh_runtime["sync_factory"].assert_not_called()
    fake_ssh_runtime["_ensure_remote_dirs"].assert_not_called()
    commands = [str(call.args[0]) for call in run_ssh.call_args_list]
    assert not any("tar " in command or "scp " in command for command in commands)
    assert not any(".hermes" in command for command in commands)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(
    "path, remote_root, local_root, expected",
    [
        (f"{_LOCAL_ROOT}/t_abc", _REMOTE_ROOT, _LOCAL_ROOT, f"{_REMOTE_ROOT}/t_abc"),
        (f"{_LOCAL_ROOT}/t_abc/out/report.md", _REMOTE_ROOT, _LOCAL_ROOT,
         f"{_REMOTE_ROOT}/t_abc/out/report.md"),
        (_LOCAL_ROOT, _REMOTE_ROOT, _LOCAL_ROOT, _REMOTE_ROOT),
        (f"{_LOCAL_ROOT}-evil/t_abc", _REMOTE_ROOT, _LOCAL_ROOT, None),
        ("/tmp/other/t_abc", _REMOTE_ROOT, _LOCAL_ROOT, None),
        ("t_abc/report.md", _REMOTE_ROOT, _LOCAL_ROOT, None),
        (f"{_LOCAL_ROOT}/t_abc/../t_def", _REMOTE_ROOT, _LOCAL_ROOT, None),
        (f"{_LOCAL_ROOT}/t_abc", "/", _LOCAL_ROOT, None),
        (f"{_LOCAL_ROOT}/t_abc", "relative/work", _LOCAL_ROOT, None),
        (f"{_LOCAL_ROOT}/t_abc", "/srv/../etc", _LOCAL_ROOT, None),
        (f"{_LOCAL_ROOT}/t_abc", _REMOTE_ROOT, "/", None),
        (f"{_LOCAL_ROOT}/t_abc", "", _LOCAL_ROOT, None),
    ],
)
def test_map_ssh_remote_workspace(path, remote_root, local_root, expected):
    assert map_ssh_remote_workspace(
        path, remote_root=remote_root, local_root=local_root,
    ) == expected


@pytest.mark.platforms("windows")
def test_map_ssh_remote_workspace_returns_none_on_windows():
    assert map_ssh_remote_workspace(
        f"{_LOCAL_ROOT}/t_abc", remote_root=_REMOTE_ROOT, local_root=_LOCAL_ROOT,
    ) is None


@pytest.mark.platforms("posix")
def test_ssh_remote_workspace_from_env(mapped_env, monkeypatch):
    assert ssh_remote_workspace_from_env(f"{_LOCAL_ROOT}/t_abc") == f"{_REMOTE_ROOT}/t_abc"
    assert ssh_remote_workspace_from_env("/tmp/other") is None
    monkeypatch.delenv("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT")
    assert ssh_remote_workspace_from_env(f"{_LOCAL_ROOT}/t_abc") is None


@pytest.mark.platforms("posix")
def test_coerce_ssh_remote_cwd_maps_workspace(mapped_env):
    assert coerce_ssh_remote_cwd(f"{_LOCAL_ROOT}/t_abc", "ssh") == f"{_REMOTE_ROOT}/t_abc"
    assert coerce_ssh_remote_cwd(f"{_LOCAL_ROOT}-evil/t_abc", "ssh") == f"{_LOCAL_ROOT}-evil/t_abc"
    assert coerce_ssh_remote_cwd("/tmp/elsewhere", "ssh") == "/tmp/elsewhere"
    assert coerce_ssh_remote_cwd(f"{_LOCAL_ROOT}/t_abc", "local") == f"{_LOCAL_ROOT}/t_abc"


@pytest.mark.platforms("posix")
def test_resolve_ssh_path_maps_absolute_local_workspace_path(mapped_env, monkeypatch):
    monkeypatch.setattr("tools.terminal_tool.tool_session_cwd", lambda _task_id: None)

    mapped = _resolve_ssh_path(f"{_LOCAL_ROOT}/t_abc/out/report.md", "t_map")
    assert mapped == PurePosixPath(f"{_REMOTE_ROOT}/t_abc/out/report.md")
    assert _resolve_ssh_path("/tmp/elsewhere/report.md", "t_map") == PurePosixPath(
        "/tmp/elsewhere/report.md")


@pytest.mark.platforms("posix")
def test_relative_path_anchors_on_remote_workspace(mapped_env, monkeypatch):
    monkeypatch.setattr("tools.terminal_tool.tool_session_cwd",
                        lambda _task_id: f"{_LOCAL_ROOT}/t_rel")
    monkeypatch.delenv("TERMINAL_CWD", raising=False)

    resolved = _resolve_ssh_path("out/report.md", "t_rel")
    assert resolved == PurePosixPath(f"{_REMOTE_ROOT}/t_rel/out/report.md")


@pytest.mark.platforms("posix")
def test_ssh_environment_mkdirs_mapped_remote_workspace(
    monkeypatch, fake_ssh_runtime, mapped_env,
):
    calls = []

    def fake_run_ssh(_self, command, timeout):
        calls.append(command)
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(ssh_env.SSHEnvironment, "_run_ssh", fake_run_ssh)
    env = SSHEnvironment(
        host="acer", user="hermes-runner", cwd=f"{_LOCAL_ROOT}/t_abc",
        sync_files=False, passthrough_env=False, remote_workspace_root=_REMOTE_ROOT,
    )
    assert env.cwd == f"{_REMOTE_ROOT}/t_abc"
    assert any(f"mkdir -p -- {_REMOTE_ROOT}/t_abc" in command for command in calls)
    fake_ssh_runtime["_ensure_remote_dirs"].assert_not_called()
    fake_ssh_runtime["sync_factory"].assert_not_called()


@pytest.mark.platforms("posix")
def test_no_mkdir_when_mapping_unset(monkeypatch, fake_ssh_runtime):
    monkeypatch.delenv("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_WORKSPACES_ROOT", raising=False)
    calls = []

    def fake_run_ssh(_self, command, timeout):
        calls.append(command)
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(ssh_env.SSHEnvironment, "_run_ssh", fake_run_ssh)
    SSHEnvironment(
        host="acer", user="hermes-runner", cwd=f"{_LOCAL_ROOT}/t_abc",
        sync_files=False, passthrough_env=False,
    )
    assert calls == []


@pytest.mark.platforms("posix")
def test_run_bash_exports_kanban_workspace(monkeypatch, fake_ssh_runtime, mapped_env):
    env = SSHEnvironment(
        host="acer", user="hermes-runner", cwd=f"{_LOCAL_ROOT}/t_export",
        sync_files=False, passthrough_env=False, remote_workspace_root=_REMOTE_ROOT,
    )
    captured = _capture_run_bash(monkeypatch, env, "pwd")
    script = _remote_script(captured)
    export_line = f"export HERMES_KANBAN_WORKSPACE={_REMOTE_ROOT}/t_export"
    assert export_line in script
    assert script.index(export_line) < script.index("pwd")


@pytest.mark.platforms("posix")
def test_run_bash_without_mapping_has_no_export(monkeypatch, fake_ssh_runtime):
    monkeypatch.delenv("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_WORKSPACES_ROOT", raising=False)
    env = SSHEnvironment(
        host="acer", user="hermes-runner", cwd="/opt/elsewhere",
        sync_files=False, passthrough_env=False,
    )
    captured = _capture_run_bash(monkeypatch, env)
    assert "HERMES_KANBAN_WORKSPACE" not in _remote_script(captured)


@pytest.mark.platforms("posix")
def test_passthrough_disabled_sends_no_env_or_send_env(
    monkeypatch, fake_ssh_runtime, mapped_env,
):
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "secret-marker-passthrough")
    resolver = MagicMock(side_effect=AssertionError("passthrough resolver must not run"))
    monkeypatch.setattr(ssh_env, "resolve_passthrough_env", resolver)
    env = SSHEnvironment(
        host="acer", user="hermes-runner", cwd=f"{_LOCAL_ROOT}/t_nopass",
        sync_files=False, passthrough_env=False, remote_workspace_root=_REMOTE_ROOT,
    )
    captured = _capture_run_bash(monkeypatch, env)
    assert not any(arg.startswith("SendEnv=") for arg in captured["cmd"])
    assert captured["env"] is None
    assert env._snapshot_excluded_passthrough_names() == ()
    assert not resolver.called


@pytest.mark.platforms("posix")
def test_remote_argv_contains_no_secret(monkeypatch, fake_ssh_runtime, mapped_env):
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "secret-marker-argv")
    env = SSHEnvironment(
        host="acer", user="hermes-runner", cwd=f"{_LOCAL_ROOT}/t_secret",
        sync_files=False, passthrough_env=False, remote_workspace_root=_REMOTE_ROOT,
    )
    captured = _capture_run_bash(monkeypatch, env)
    joined = " ".join(captured["cmd"])
    assert "secret-marker-argv" not in joined
    assert "secret-marker-argv" not in _remote_script(captured)


def test_ssh_pre_rejects_sync_on_with_mapping():
    base = {"ssh_host": "h", "ssh_user": "u", "ssh_remote_workspace_root": _REMOTE_ROOT}
    assert _ssh_pre({**base, "ssh_sync_files": True}) is False
    assert _ssh_pre({**base, "ssh_sync_files": False}) is True


@pytest.mark.parametrize("root", ["/", "relative/work", "/srv/../etc"])
def test_ssh_pre_rejects_invalid_remote_root(root):
    assert _ssh_pre({
        "ssh_host": "h", "ssh_user": "u", "ssh_sync_files": False,
        "ssh_remote_workspace_root": root,
    }) is False


def test_ssh_pre_rejects_bad_fallback():
    assert _ssh_pre({
        "ssh_host": "h", "ssh_user": "u", "ssh_sync_files": False,
        "ssh_remote_workspace_root": _REMOTE_ROOT, "ssh_unreachable_fallback": "remote",
    }) is False
    assert _ssh_pre({
        "ssh_host": "h", "ssh_user": "u", "ssh_sync_files": False,
        "ssh_remote_workspace_root": _REMOTE_ROOT, "ssh_unreachable_fallback": "local",
    }) is True
