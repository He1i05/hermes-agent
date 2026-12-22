"""Stage 2 local fallback override: HERMES_KANBAN_FALLBACK_BACKEND=local forces local config."""

from __future__ import annotations


def test_get_env_config_local_override(monkeypatch, tmp_path):
    from tools.terminal_tool import _get_env_config

    workspace = tmp_path / "shadow-ws"
    workspace.mkdir()
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_SSH_HOST", "127.0.0.1")
    monkeypatch.setenv("TERMINAL_SSH_USER", "hermes-runner")
    monkeypatch.setenv("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT", "/srv/hermes-work/kanban")
    monkeypatch.setenv("TERMINAL_CWD", str(workspace))
    monkeypatch.setenv("HERMES_KANBAN_FALLBACK_BACKEND", "local")

    config = _get_env_config()
    assert config["env_type"] == "local"
    assert config["cwd"] == str(workspace)
    assert config["ssh_remote_workspace_root"] == "/srv/hermes-work/kanban"


def test_override_absent_unchanged_ssh(monkeypatch, tmp_path):
    from terminal_backends import workspace_paths
    from tools.terminal_tool import _get_env_config

    workspace = tmp_path / "shadow-ws"
    workspace.mkdir()
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_SSH_HOST", "127.0.0.1")
    monkeypatch.setenv("TERMINAL_SSH_USER", "hermes-runner")
    monkeypatch.setenv("TERMINAL_CWD", str(workspace))
    monkeypatch.delenv("HERMES_KANBAN_FALLBACK_BACKEND", raising=False)
    monkeypatch.delenv("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT", raising=False)

    config = _get_env_config()
    assert config["env_type"] == "ssh"
    assert workspace_paths._terminal_env_type_for_task("t_default") == "ssh"
