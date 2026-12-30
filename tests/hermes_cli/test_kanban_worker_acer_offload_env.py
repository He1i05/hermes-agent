"""Dispatcher spawn env: the D4 test-offload opt-in reaches offload-role workers.

`scripts/run_tests_acer.py` only offloads when the calling worker's env carries
`HERMES_TEST_ACER=auto|require`. The dispatcher used to pass no such flag, so every
builder/scout/reviewer `scripts/run_tests.sh` run stayed Pi-local. Allowed-role workers
now get `HERMES_TEST_ACER=auto` unless the environment already pins a value; other
profiles stay unset so their test runs remain byte-identical.
"""

from __future__ import annotations

import subprocess

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd


def _spawn_env(
    monkeypatch,
    tmp_path,
    assignee: str,
    *,
    preset: dict[str, str] | None = None,
) -> dict[str, str]:
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    home.joinpath("config.yaml").write_text("{}\n", encoding="utf-8")
    if assignee != "default":
        profile = home / "profiles" / assignee
        profile.mkdir(parents=True, exist_ok=True)
        profile.joinpath("config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_TEST_ACER", raising=False)
    for key, value in (preset or {}).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(kb, "worker_logs_dir", lambda board=None: tmp_path / "logs")
    captured: dict[str, dict[str, str]] = {}

    class _Proc:
        pid = 5150

    def _fake_popen(cmd, **kwargs):
        captured["env"] = dict(kwargs["env"])
        return _Proc()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    task = kb.Task(
        id="t_acer_offload_env",
        title="offload env",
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
        current_run_id=7,
    )
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    assert kbd._default_spawn(task, str(workspace)) == 5150
    return captured["env"]


@pytest.mark.parametrize("assignee", ["builder", "scout", "reviewer"])
def test_allowed_role_workers_get_auto_test_offload(monkeypatch, tmp_path, assignee):
    env = _spawn_env(monkeypatch, tmp_path, assignee)
    assert env["HERMES_PROFILE"] == assignee
    assert env["HERMES_TEST_ACER"] == "auto"


@pytest.mark.parametrize("assignee", ["wiki-keeper", "default", "elias"])
def test_other_role_workers_keep_test_offload_unset(monkeypatch, tmp_path, assignee):
    env = _spawn_env(monkeypatch, tmp_path, assignee)
    assert "HERMES_TEST_ACER" not in env


def test_explicit_offload_switch_is_not_overridden(monkeypatch, tmp_path):
    env = _spawn_env(monkeypatch, tmp_path, "builder", preset={"HERMES_TEST_ACER": "off"})
    assert env["HERMES_TEST_ACER"] == "off"
