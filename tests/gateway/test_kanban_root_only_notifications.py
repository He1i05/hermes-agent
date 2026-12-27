"""Kanban notification noise controls: terminal-only wakes and child-blocked rollup.

Covers ``kanban.wake_terminal_only`` (review/changes/crashed/timed_out no longer
wake while pings + cursor behaviour stay intact) and ``kanban.rollup_child_blocks``
(an unsubscribed blocked descendant wakes its subscribed ancestor once, naming the
child and reason).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn


class RecordingAdapter:
    def __init__(self):
        self.sent = []
        self.handled = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append({"chat_id": chat_id, "text": text, "metadata": metadata or {}})

    async def handle_message(self, event):
        self.handled.append(event)
        event._gateway_accepted = True


async def _run_one_notifier_tick(monkeypatch, runner):
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        if delay == 5:
            return
        runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await runner._kanban_notifier_watcher(interval=1)


def _make_runner(adapter):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()
    return runner


def _wake_text(adapter):
    assert len(adapter.handled) == 1, f"expected exactly one wake turn, got {len(adapter.handled)}"
    return getattr(adapter.handled[0], "text", "") or ""


def _init_board(tmp_path, monkeypatch, name):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / name))
    kb.init_db()


def _write_kanban_config(**settings):
    from hermes_constants import get_hermes_home

    home = Path(get_hermes_home())
    home.mkdir(parents=True, exist_ok=True)
    lines = ["kanban:"]
    for key, value in settings.items():
        lines.append(f"  {key}: {'true' if value else 'false'}")
    (home / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _subscribed_event(kind, payload, *, mode="notify+wake", title=None):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title=title or f"{kind} task", assignee="worker")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat-1", chat_type="dm",
            delivery_mode=mode,
        )
        kb._append_event(conn, tid, kind, payload)
        return tid
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# kanban.wake_terminal_only
# ---------------------------------------------------------------------------

_SUPPRESSED_KINDS = [
    ("review_requested", {"summary": "ready for review"}),
    ("changes_requested", {"reason": "please fix", "reviewer": "scout", "implementer": "builder"}),
    ("crashed", {}),
    ("timed_out", {"limit_seconds": 3600}),
]

_ALLOWED_KINDS = [
    ("completed", {"summary": "done"}),
    ("blocked", {"reason": "needs input", "kind": "needs_input"}),
    ("gave_up", {"failures": 2, "error": "spawn failed"}),
    ("block_loop_detected", {"reason": "loop", "kind": "transient", "recurrences": 2}),
]


@pytest.mark.parametrize("kind,payload", _SUPPRESSED_KINDS)
def test_wake_terminal_only_suppresses_non_terminal_wake_but_keeps_ping(tmp_path, monkeypatch, kind, payload):
    _init_board(tmp_path, monkeypatch, f"wake-suppressed-{kind}.db")
    _write_kanban_config(wake_terminal_only=True)
    tid = _subscribed_event(kind, payload)

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert len(adapter.sent) == 1, "passive ping behavior is unchanged for filtered wake kinds"
    assert tid in adapter.sent[0]["text"]
    assert adapter.handled == [], f"{kind} must not wake the main chat under wake_terminal_only"
    conn = kbc.connect()
    try:
        _, remaining = kbn.unseen_events_for_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat-1", kinds=[kind],
        )
    finally:
        conn.close()
    assert remaining == [], "the cursor still advances past a wake-suppressed event"


@pytest.mark.parametrize("kind,payload", _ALLOWED_KINDS)
def test_wake_terminal_only_still_wakes_on_terminal_outcomes(tmp_path, monkeypatch, kind, payload):
    _init_board(tmp_path, monkeypatch, f"wake-allowed-{kind}.db")
    _write_kanban_config(wake_terminal_only=True)
    tid = _subscribed_event(kind, payload)

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert len(adapter.sent) == 1
    assert tid in _wake_text(adapter)


def test_legacy_default_still_wakes_on_review_requested(tmp_path, monkeypatch):
    """Default config (wake_terminal_only false) restores the legacy wake behavior."""
    _init_board(tmp_path, monkeypatch, "wake-legacy.db")
    tid = _subscribed_event("review_requested", {"summary": "ready for review"})

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert len(adapter.sent) == 1
    assert tid in _wake_text(adapter)


# ---------------------------------------------------------------------------
# kanban.rollup_child_blocks
# ---------------------------------------------------------------------------


def _root_with_child(root_title="root orchestrator", child_title="child work"):
    conn = kbc.connect()
    try:
        root = kb.create_task(conn, title=root_title, assignee="builder")
        kbn.add_notify_sub(
            conn, task_id=root, platform="telegram", chat_id="chat-1", chat_type="dm",
            delivery_mode="notify+wake",
        )
        child = kb.create_task(conn, title=child_title, assignee="worker", parents=[root])
        assert kbn.list_notify_subs(conn, child) == [], "roots_only skips child subscriptions"
        return root, child
    finally:
        conn.close()


def _block_child(child, reason="needs API key"):
    conn = kbc.connect()
    try:
        # Children of an open parent park in `todo`; a real parent-gated promotion
        # makes them ready before they can block. Force ready here and block without a
        # claimed run (claim_task enforces the parent gate for running cards).
        conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (child,))
        conn.commit()
        assert kb.block_task(conn, child, reason=reason) is True
    finally:
        conn.close()


def test_blocked_child_rolls_up_to_subscribed_root_once(tmp_path, monkeypatch):
    _init_board(tmp_path, monkeypatch, "rollup-once.db")
    _write_kanban_config(auto_subscribe_roots_only=True, rollup_child_blocks=True)
    root, child = _root_with_child()
    _block_child(child, reason="needs API key")

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert len(adapter.sent) == 1
    assert child in adapter.sent[0]["text"]
    wake = _wake_text(adapter)
    assert child in wake, "the rollup wake must name the blocked child"
    assert "needs API key" in wake, "the rollup wake must carry the child's block reason"

    # Second tick: the ancestor's cursor advanced past the child event, so the
    # rollup is delivered once (existing cursor-based dedup).
    runner2 = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner2))
    assert len(adapter.sent) == 1
    assert len(adapter.handled) == 1
    assert root  # root kept subscribed; child is still unsubscribed


@pytest.mark.parametrize(
    "kind,payload,reason_token",
    [
        ("blocked", {"reason": "child stuck"}, "child stuck"),
        ("gave_up", {"failures": 2, "error": "spawn failed"}, "spawn failed"),
        ("block_loop_detected", {"reason": "loop stuck", "kind": "transient", "recurrences": 2}, "loop stuck"),
    ],
)
def test_unsubscribed_child_block_kinds_roll_up(tmp_path, monkeypatch, kind, payload, reason_token):
    _init_board(tmp_path, monkeypatch, f"rollup-{kind}.db")
    _write_kanban_config(auto_subscribe_roots_only=True, rollup_child_blocks=True)
    _root, child = _root_with_child()
    conn = kbc.connect()
    try:
        kb._append_event(conn, child, kind, payload)
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    wake = _wake_text(adapter)
    assert child in wake
    assert reason_token in wake


def test_grandchild_block_walks_multi_level_ancestors_to_root(tmp_path, monkeypatch):
    _init_board(tmp_path, monkeypatch, "rollup-multi.db")
    _write_kanban_config(auto_subscribe_roots_only=True, rollup_child_blocks=True)
    conn = kbc.connect()
    try:
        root = kb.create_task(conn, title="root orchestrator", assignee="builder")
        kbn.add_notify_sub(
            conn, task_id=root, platform="telegram", chat_id="chat-1", chat_type="dm",
            delivery_mode="notify+wake",
        )
        mid = kb.create_task(conn, title="mid card", assignee="worker", parents=[root])
        leaf = kb.create_task(conn, title="leaf card", assignee="worker", parents=[mid])
        assert kbn.list_notify_subs(conn, mid) == []
        assert kbn.list_notify_subs(conn, leaf) == []
    finally:
        conn.close()
    _block_child(leaf, reason="leaf blocked hard")

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert len(adapter.sent) == 1
    wake = _wake_text(adapter)
    assert leaf in wake
    assert "leaf blocked hard" in wake


def test_subscribed_child_is_not_also_rolled_up_to_root(tmp_path, monkeypatch):
    _init_board(tmp_path, monkeypatch, "rollup-no-dup.db")
    _write_kanban_config(auto_subscribe_roots_only=True, rollup_child_blocks=True)
    root, child = _root_with_child()
    conn = kbc.connect()
    try:
        # The child holds its own subscription for the same destination.
        kbn.add_notify_sub(
            conn, task_id=child, platform="telegram", chat_id="chat-1", chat_type="dm",
            delivery_mode="notify+wake",
        )
        root_cursor_before = kbn.list_notify_subs(conn, root)[0]["last_event_id"]
        kb._append_event(conn, child, "blocked", {"reason": "child owns its sub"})
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert len(adapter.sent) == 1, "the child's own subscription is the only delivery"
    assert len(adapter.handled) == 1, "no duplicate rollup wake to the root"
    wake = _wake_text(adapter)
    assert child in wake
    assert "child owns its sub" in adapter.sent[0]["text"]
    conn = kbc.connect()
    try:
        root_cursor_after = kbn.list_notify_subs(conn, root)[0]["last_event_id"]
    finally:
        conn.close()
    assert root_cursor_after == root_cursor_before


def test_late_root_subscribe_does_not_replay_pre_subscription_child_block(tmp_path, monkeypatch):
    """Regression: a subscription created after a descendant blocked starts caught up.

    The rollup compares global task_events ids, so the subscription baseline must be the
    global max (not the subscribed task's own max) or stale child blocks replay at tick.
    """
    _init_board(tmp_path, monkeypatch, "rollup-no-replay.db")
    _write_kanban_config(auto_subscribe_roots_only=True, rollup_child_blocks=True)
    conn = kbc.connect()
    try:
        root = kb.create_task(conn, title="late root", assignee="builder")
        child = kb.create_task(conn, title="old child", assignee="worker", parents=[root])
        kb._append_event(conn, child, "blocked", {"reason": "old child block"})
        # Subscribe AFTER the child blocked: new subs start caught up, never replaying history.
        kbn.add_notify_sub(
            conn, task_id=root, platform="telegram", chat_id="chat-1", chat_type="dm",
            delivery_mode="notify+wake",
        )
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert adapter.sent == [], "pre-subscription child block must not be replayed as a ping"
    assert adapter.handled == [], "pre-subscription child block must not wake the main chat"

    # A descendant event recorded AFTER the subscription still rolls up.
    conn = kbc.connect()
    try:
        kb._append_event(conn, child, "blocked", {"reason": "fresh child block"})
    finally:
        conn.close()
    fresh_adapter = RecordingAdapter()
    asyncio.run(_run_one_notifier_tick(monkeypatch, _make_runner(fresh_adapter)))

    assert len(fresh_adapter.sent) == 1
    wake = _wake_text(fresh_adapter)
    assert child in wake
    assert "fresh child block" in wake


def test_intermediate_subscribed_ancestor_prevents_duplicate_rollup(tmp_path, monkeypatch):
    """A leaf block rolls up once per destination: the nearest subscribed ancestor owns it."""
    _init_board(tmp_path, monkeypatch, "rollup-mid-sub.db")
    _write_kanban_config(auto_subscribe_roots_only=True, rollup_child_blocks=True)
    conn = kbc.connect()
    try:
        root = kb.create_task(conn, title="root orchestrator", assignee="builder")
        kbn.add_notify_sub(
            conn, task_id=root, platform="telegram", chat_id="chat-1", chat_type="dm",
            delivery_mode="notify+wake",
        )
        mid = kb.create_task(conn, title="mid card", assignee="worker", parents=[root])
        kbn.add_notify_sub(
            conn, task_id=mid, platform="telegram", chat_id="chat-1", chat_type="dm",
            delivery_mode="notify+wake",
        )
        leaf = kb.create_task(conn, title="leaf card", assignee="worker", parents=[mid])
        assert kbn.list_notify_subs(conn, leaf) == []
    finally:
        conn.close()
    _block_child(leaf, reason="leaf blocked once")

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert len(adapter.sent) == 1, "the leaf block must roll up once per destination"
    assert len(adapter.handled) == 1, "no duplicate rollup wake from a further ancestor"
    wake = _wake_text(adapter)
    assert leaf in wake
    assert "leaf blocked once" in wake

    # Second tick: the delivering subscription advanced its cursor, still one delivery.
    asyncio.run(_run_one_notifier_tick(monkeypatch, _make_runner(adapter)))
    assert len(adapter.sent) == 1
    assert len(adapter.handled) == 1


def test_rollup_disabled_keeps_unsubscribed_child_silent(tmp_path, monkeypatch):
    """Rollback switch: rollup_child_blocks false restores legacy silent behavior."""
    _init_board(tmp_path, monkeypatch, "rollup-off.db")
    _write_kanban_config(auto_subscribe_roots_only=True, rollup_child_blocks=False)
    _root, child = _root_with_child()
    conn = kbc.connect()
    try:
        kb._append_event(conn, child, "blocked", {"reason": "silent child"})
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert adapter.sent == []
    assert adapter.handled == []


def test_legacy_default_leaves_unsubscribed_child_block_quiet(tmp_path, monkeypatch):
    """Default config (rollup_child_blocks false) keeps the legacy no-rollup behavior."""
    _init_board(tmp_path, monkeypatch, "rollup-legacy-default.db")
    conn = kbc.connect()
    try:
        root = kb.create_task(conn, title="legacy root", assignee="builder")
        child = kb.create_task(conn, title="legacy child", assignee="worker", parents=[root])
        # Root subscribed after the child exists, so the child has no subscription.
        kbn.add_notify_sub(
            conn, task_id=root, platform="telegram", chat_id="chat-1", chat_type="dm",
            delivery_mode="notify+wake",
        )
        assert kbn.list_notify_subs(conn, child) == []
        kb._append_event(conn, child, "blocked", {"reason": "legacy silent child"})
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert adapter.sent == []
    assert adapter.handled == []
