"""Gateway `/kanban create` honors root-only auto-subscribe and explicit subscribe still works."""

from __future__ import annotations

from pathlib import Path

import pytest

from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner, _profile_runtime_scope
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn


@pytest.fixture(autouse=True)
def reset_multiplex():
    from agent.secret_scope import set_multiplex_active

    set_multiplex_active(False)
    yield
    set_multiplex_active(False)


def _source():
    from gateway.config import Platform
    from gateway.session import SessionSource

    return SessionSource(platform=Platform.TELEGRAM, chat_id="chat1", chat_type="dm", user_id="u1")


def _write_config(home: Path) -> None:
    from hermes_cli.config import atomic_config_write

    home.mkdir(parents=True, exist_ok=True)
    atomic_config_write(
        home / "config.yaml",
        {"kanban": {"auto_subscribe_on_create": True, "auto_subscribe_roots_only": True}},
    )


@pytest.mark.asyncio
async def test_gateway_roots_only_skips_child_but_explicit_subscribe_still_works(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / "home"
    _write_config(home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)

    runner = GatewayRunner.__new__(GatewayRunner)
    source = _source()
    with _profile_runtime_scope(home):
        root_reply = await runner._handle_kanban_command(
            MessageEvent(text='/kanban create "root gw" --assignee alice', source=source)
        )
        assert "subscribed" in root_reply.lower()
        with kbc.connect() as conn:
            root = next(task for task in kb.list_tasks(conn) if task.title == "root gw")
            assert len(kbn.list_notify_subs(conn, root.id)) == 1

        child_reply = await runner._handle_kanban_command(
            MessageEvent(text=f'/kanban create "child gw" --assignee alice --parent {root.id}', source=source)
        )
        assert "subscribed" not in child_reply.lower()
        with kbc.connect() as conn:
            child = next(task for task in kb.list_tasks(conn) if task.title == "child gw")
            assert kbn.list_notify_subs(conn, child.id) == []

        # Explicit kanban notify-subscribe is preserved regardless of roots_only.
        await runner._handle_kanban_command(
            MessageEvent(
                text=f"/kanban notify-subscribe {child.id} --platform telegram --chat-id chat1",
                source=source,
            )
        )
        with kbc.connect() as conn:
            subs = kbn.list_notify_subs(conn, child.id)
            assert len(subs) == 1
            assert subs[0]["chat_id"] == "chat1"
