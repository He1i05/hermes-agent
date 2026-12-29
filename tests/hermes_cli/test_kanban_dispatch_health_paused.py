"""``kanban.max_spawn: 0`` is an intentional operator pause, not capacity saturation.

With ``max_spawn`` at 0 the dispatcher previously set ``capacity_blocked="max_spawn N/0"``
and the health classifier reported "capacity saturated (backpressure)" with advice to
raise a per-profile cap — a knob that cannot unpause the board. These tests pin:

* the spawn budget flags ``spawning_paused`` and leaves ``capacity_blocked`` unset;
* normal ``max_spawn > 0`` behavior is unchanged;
* ``assess_tick`` classifies ``paused`` before capacity (even with saturation, memory
  pressure and a locked board present) and the warning names the pause + resume commands,
  never the per-profile cap advice;
* the tracker keeps a separate pause bucket so a pause warns promptly after capacity
  ticks and is throttled on its own window.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_dispatch_health as kdh


@pytest.fixture
def paused_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / "kanban-home"))
    (home / "config.yaml").write_text("kanban:\n  max_spawn: 0\n", encoding="utf-8")
    kb.init_db()
    return home


def _budget(monkeypatch, *, max_spawn, running_count, max_in_progress=None):
    monkeypatch.setattr(kbd, "count_running_tasks", lambda _conn: running_count)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda: "ok")
    res = kb.DispatchResult()
    may_spawn, budget = kbd._tick_spawn_budget(
        None, res, max_spawn=max_spawn, max_in_progress=max_in_progress, board=None,
    )
    return res, may_spawn, budget


def _paused_health(queued=4):
    return kdh.assess_tick(
        [kb.DispatchResult(spawning_paused="max_spawn=0", ready_queued=queued)],
        ready_pending=True,
    )


# ---------------------------------------------------------------------------
# Spawn budget flags the pause
# ---------------------------------------------------------------------------


def test_spawn_budget_max_spawn_zero_flags_pause_not_capacity(monkeypatch):
    res, may_spawn, budget = _budget(monkeypatch, max_spawn=0, running_count=4)

    assert (may_spawn, budget) == (False, None)
    assert res.spawning_paused == "max_spawn=0"
    assert res.capacity_blocked is None


def test_spawn_budget_negative_max_spawn_is_paused_with_exact_value(monkeypatch):
    res, may_spawn, budget = _budget(monkeypatch, max_spawn=-1, running_count=0)

    assert (may_spawn, budget) == (False, None)
    assert res.spawning_paused == "max_spawn=-1"
    assert res.capacity_blocked is None


def test_spawn_budget_max_spawn_positive_behavior_unchanged(monkeypatch):
    res, may_spawn, budget = _budget(monkeypatch, max_spawn=2, running_count=1)
    assert (may_spawn, budget) == (True, 1)
    assert res.spawning_paused is None
    assert res.capacity_blocked is None

    res, may_spawn, budget = _budget(monkeypatch, max_spawn=2, running_count=2)
    assert (may_spawn, budget) == (False, None)
    assert res.spawning_paused is None
    assert res.capacity_blocked == "max_spawn 2/2"


def test_max_spawn_zero_pauses_dispatch_end_to_end(paused_home, all_assignees_spawnable, monkeypatch):
    spawns: list[str] = []
    with kbc.connect_closing() as conn:
        for i in range(4):
            busy = kb.create_task(conn, title=f"busy-{i}", assignee="builder", workspace_kind="scratch")
            assert kb.claim_task(conn, busy) is not None
        queued = kb.create_task(conn, title="queued", assignee="builder", workspace_kind="scratch")

        caps = kbd.resolve_dispatch_caps()
        assert caps["max_spawn"] == 0
        res = kbd.dispatch_once(
            conn,
            spawn_fn=lambda task, _ws, board=None: spawns.append(task.id) or 9999,
            **caps,
        )

        assert spawns == []
        assert res.spawning_paused == "max_spawn=0"
        assert res.capacity_blocked is None
        assert res.ready_queued == 1
        health = kdh.assess_tick([res], ready_pending=True)
        assert health.kind == "paused"
        assert health.paused == "max_spawn=0"
        assert health.queued == 1
        assert kb.get_task(conn, queued).status == "ready"


# ---------------------------------------------------------------------------
# Tick classification
# ---------------------------------------------------------------------------


def test_assess_tick_paused():
    health = _paused_health(queued=4)

    assert health.kind == "paused"
    assert health.paused == "max_spawn=0"
    assert health.queued == 4


@pytest.mark.parametrize(
    "extra",
    [
        {"skipped_per_profile_capped": [("t1", "builder", 2)], "skipped_per_profile_limits": {"builder": 2}},
        {"memory_pressure": "critical"},
        {"skipped_locked": True},
        {"capacity_blocked": "max_in_progress 4/4"},
        {
            "skipped_per_profile_capped": [("t1", "builder", 2)],
            "skipped_per_profile_limits": {"builder": 2},
            "memory_pressure": "critical",
            "skipped_locked": True,
            "capacity_blocked": "max_in_progress 4/4",
        },
    ],
)
def test_paused_wins_over_saturation_pressure_and_lock(extra):
    res = kb.DispatchResult(spawning_paused="max_spawn=0", ready_queued=3, **extra)
    health = kdh.assess_tick([res], ready_pending=True)

    assert health.kind == "paused"
    assert health.paused == "max_spawn=0"
    assert health.ready_queued == 3
    # queued prefers the per-profile saturation count when one is present
    assert health.queued == (1 if "skipped_per_profile_capped" in extra else 3)


def test_no_ready_work_or_a_spawn_is_ok_even_when_paused():
    paused = kb.DispatchResult(spawning_paused="max_spawn=0", ready_queued=4)
    assert kdh.assess_tick([paused], ready_pending=False).kind == "ok"

    spawned = kb.DispatchResult(
        spawning_paused="max_spawn=0", spawned=[("t1", "builder", "/tmp/ws")], ready_queued=4,
    )
    assert kdh.assess_tick([spawned], ready_pending=True).kind == "ok"


# ---------------------------------------------------------------------------
# Warning text
# ---------------------------------------------------------------------------


def test_capacity_warning_for_max_spawn_advises_raising_max_spawn():
    health = kdh.assess_tick(
        [kb.DispatchResult(capacity_blocked="max_spawn 2/2", ready_queued=1)],
        ready_pending=True,
    )
    msg = kdh.format_capacity_warning(health, 6)

    assert "max_spawn 2/2" in msg
    assert "Raise kanban.max_spawn" in msg
    assert "max_in_progress_per_profile" not in msg


def test_capacity_warning_for_global_cap_keeps_per_profile_advice():
    health = kdh.assess_tick(
        [kb.DispatchResult(capacity_blocked="max_in_progress 4/4", ready_queued=1)],
        ready_pending=True,
    )
    msg = kdh.format_capacity_warning(health, 6)

    assert "max_in_progress 4/4" in msg
    assert "Raise kanban.max_in_progress_per_profile" in msg


def test_paused_warning_names_pause_and_resume_commands_not_per_profile_caps():
    msg = kdh.format_paused_warning(_paused_health(queued=4), 6)

    assert "PAUSED" in msg
    assert "kanban.max_spawn=0" in msg
    assert "queued=4" in msg
    assert "6 consecutive ticks" in msg
    assert "hermes config set kanban.max_spawn" in msg
    assert "hermes config unset kanban.max_spawn" in msg
    assert "max_in_progress_per_profile" not in msg
    assert "capacity saturated" not in msg
    assert "dispatcher stuck" not in msg


# ---------------------------------------------------------------------------
# Tracker streaks and throttling
# ---------------------------------------------------------------------------


def test_tracker_emits_one_paused_warning_per_throttle_window():
    tracker = kdh.DispatcherHealthTracker()
    observed = [tracker.observe(_paused_health(), now=1000 + i) for i in range(6)]
    emitted = [w for w in observed if w]

    assert len(emitted) == 1
    msg = emitted[0]
    assert "PAUSED" in msg
    assert "kanban.max_spawn=0" in msg
    assert "queued=4" in msg
    assert "hermes config set kanban.max_spawn" in msg
    assert "max_in_progress_per_profile" not in msg
    assert "capacity saturated" not in msg

    # Suppressed inside the throttle window...
    last_warned_at = 1005
    assert tracker.observe(_paused_health(), now=last_warned_at + 10) is None
    # ...and emitted again once WARN_THROTTLE_SECONDS has elapsed.
    again = tracker.observe(
        _paused_health(), now=last_warned_at + kdh.WARN_THROTTLE_SECONDS
    )
    assert again is not None
    assert "PAUSED" in again


def test_ok_resets_paused_streak():
    tracker = kdh.DispatcherHealthTracker()
    for i in range(4):
        assert tracker.observe(_paused_health(), now=100 + i) is None

    ok = kdh.assess_tick([kb.DispatchResult()], ready_pending=False)
    assert tracker.observe(ok, now=110) is None

    for i in range(5):
        assert tracker.observe(_paused_health(), now=111 + i) is None
    warning = tracker.observe(_paused_health(), now=120)
    assert warning is not None
    assert "6 consecutive ticks" in warning


def test_paused_after_capacity_warns_promptly_on_its_own_bucket():
    tracker = kdh.DispatcherHealthTracker()
    capacity = kdh.assess_tick(
        [kb.DispatchResult(capacity_blocked="max_in_progress 4/4", ready_queued=2)],
        ready_pending=True,
    )
    capacity_warnings = [tracker.observe(capacity, now=1000 + i) for i in range(6)]
    cap_emitted = [w for w in capacity_warnings if w]
    assert len(cap_emitted) == 1
    assert "capacity saturated" in cap_emitted[0]

    # Pause ticks immediately after the capacity warning (well inside the
    # capacity throttle window) must still warn once their own streak reaches 6.
    paused_warnings = [tracker.observe(_paused_health(), now=1006 + i) for i in range(6)]
    paused_emitted = [w for w in paused_warnings if w]
    assert len(paused_emitted) == 1
    assert "PAUSED" in paused_emitted[0]
    assert "6 consecutive ticks" in paused_emitted[0]

    # Advancing the paused bucket reset the capacity streak: a fresh capacity
    # run needs its own six ticks, and warns again past the throttle window.
    cap_again = [tracker.observe(capacity, now=1400 + i) for i in range(6)]
    assert cap_again[:5] == [None] * 5
    assert cap_again[5] is not None
    assert "capacity saturated" in cap_again[5]
    assert "6 consecutive ticks" in cap_again[5]
