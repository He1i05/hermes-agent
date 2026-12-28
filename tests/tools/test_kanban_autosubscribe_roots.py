"""Root-only auto-subscribe policy for the kanban_create tool surface (kanban.auto_subscribe_roots_only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def _write_config(home: Path, **kanban) -> None:
    lines = ["kanban:"]
    for key, value in kanban.items():
        lines.append(f"  {key}: {'true' if value else 'false'}")
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def gateway_env(monkeypatch, tmp_path):
    """Interactive gateway chat session (no worker task) with an isolated home."""
    from hermes_constants import get_hermes_home

    home = Path(get_hermes_home())
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_SESSION_KEY", "HERMES_SESSION_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "chat-42")
    monkeypatch.setenv("HERMES_SESSION_CHAT_TYPE", "dm")

    from hermes_cli import kanban_db as kb

    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    return home


def _subs(task_id: str) -> list[dict]:
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn

    conn = kbc.connect()
    try:
        return list(kbn.list_notify_subs(conn, task_id))
    finally:
        conn.close()


def test_roots_only_subscribes_root_but_skips_child_with_parents(gateway_env):
    from tools import kanban_tools as kt

    _write_config(gateway_env, auto_subscribe_roots_only=True)
    root = json.loads(kt._handle_create({"title": "root card", "assignee": "peer"}))
    assert root["ok"] is True
    assert root["subscribed"] is True
    assert len(_subs(root["task_id"])) == 1

    child = json.loads(
        kt._handle_create({"title": "child card", "assignee": "peer", "parents": [root["task_id"]]})
    )
    assert child["ok"] is True
    assert child["subscribed"] is False
    assert _subs(child["task_id"]) == []


def test_roots_only_skips_card_created_inside_worker_session(gateway_env, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from tools import kanban_tools as kt

    _write_config(gateway_env, auto_subscribe_roots_only=True)
    conn = kbc.connect()
    try:
        worker_task = kb.create_task(conn, title="owning worker", assignee="worker")
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", worker_task)

    out = json.loads(kt._handle_create({"title": "worker follow-up", "assignee": "peer"}))
    assert out["ok"] is True
    assert out["subscribed"] is False
    assert _subs(out["task_id"]) == []


def test_legacy_default_still_auto_subscribes_child_and_worker_card(gateway_env, monkeypatch):
    """Default config (auto_subscribe_roots_only false) keeps legacy behavior."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from tools import kanban_tools as kt

    root = json.loads(kt._handle_create({"title": "legacy root", "assignee": "peer"}))
    child = json.loads(
        kt._handle_create({"title": "legacy child", "assignee": "peer", "parents": [root["task_id"]]})
    )
    assert root["subscribed"] is True
    assert child["subscribed"] is True
    assert len(_subs(child["task_id"])) == 1

    # A worker session also still auto-subscribes under the legacy default.
    conn = kbc.connect()
    try:
        worker_task = kb.create_task(conn, title="legacy worker", assignee="worker")
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", worker_task)
    follow_up = json.loads(kt._handle_create({"title": "legacy worker follow-up", "assignee": "peer"}))
    assert follow_up["subscribed"] is True
    assert len(_subs(follow_up["task_id"])) == 1


def test_roots_only_disables_child_subscription_inheritance(gateway_env):
    """A subscribed parent no longer leaks its subscription onto children under roots_only."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn

    _write_config(gateway_env, auto_subscribe_roots_only=True)
    conn = kbc.connect()
    try:
        parent = kb.create_task(conn, title="parent", assignee="peer")
        kbn.add_notify_sub(
            conn, task_id=parent, platform="telegram", chat_id="chat-42", delivery_mode="notify+wake",
        )
        child = kb.create_task(conn, title="child", assignee="peer", parents=[parent])
        assert kbn.list_notify_subs(conn, child) == []
        # Linked-after-the-fact children also stay unsubscribed.
        other = kb.create_task(conn, title="linked child", assignee="peer")
        kb.link_tasks(conn, parent, other)
        assert kbn.list_notify_subs(conn, other) == []
    finally:
        conn.close()
