"""Acer overflow rollback and pin-escape contracts (PR #16 Fix 1, spec §12.10 Row 10).

Hermetic like the Stage 3 suite: temp HERMES_HOME / kanban home, fake spawn, no ssh.
"""

from __future__ import annotations

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from tests.hermes_cli import test_kanban_acer_overflow as _stage3_suite
from tests.hermes_cli.test_kanban_acer_overflow import (
    _acer_profile,
    _events,
    _fake_default_spawn,
    _forbid_ssh,
    _kanban,
    _make_ready,
    _marker_body,
    _ok_memory,
    _overflow_block,
    _seed_availability,
    _seed_prior_spawn,
    _set_config,
)

# Re-export the suite's hermetic home fixture (pytest resolves fixtures by module attribute).
overflow_home = _stage3_suite.overflow_home


def test_disabled_rollback_releases_pinned_card_to_local_then_reenable_defers(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    """Rollback-then-revert: `enabled: false` releases a pinned card to local Pi
    dispatch; enabling overflow again restores the pin from the prior event."""
    _acer_profile(overflow_home, tmp_path)
    _ok_memory(monkeypatch)
    _forbid_ssh(monkeypatch)  # neither mode may probe/route on this path
    spawns = _fake_default_spawn(monkeypatch)

    # (a) Rollback: overflow disabled, card already holds an acer_overflow_spawn event.
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(enabled=False)))
    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "pinned-after-rollback", body=_marker_body(), priority=10)
        _seed_prior_spawn(conn, tid)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert [item[0] for item in res.spawned] == [tid]
        assert res.acer_overflow_routed == [] and res.acer_overflow_deferred == []
        assert _events(conn, tid, "acer_overflow_deferred") == []
        assert len(_events(conn, tid, "acer_overflow_spawn")) == 1  # no new routed event
        assert kb.get_task(conn, tid).status == "running"

    # (b) Re-enable with Acer unavailable: the prior event pins the card again (deferred).
    _seed_availability(overflow_home, available=False, reason="unreachable")
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    spawns = _fake_default_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        tid2 = _make_ready(conn, "pinned-after-revert", body=_marker_body(), priority=10)
        _seed_prior_spawn(conn, tid2)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [] and res.acer_overflow_routed == []
        assert tid2 in res.acer_overflow_deferred
        assert _events(conn, tid2, "acer_overflow_deferred")[-1]["reason"] == "unavailable"
        assert kb.get_task(conn, tid2).status == "ready"
        assert _events(conn, tid2, "spawn_failed") == []


def test_local_marker_still_routes_locally_while_overflow_enabled(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    """Positive control for the pin escape: `ACER-LOCAL: yes` routes locally even
    with overflow enabled and a prior acer_overflow_spawn event on the card."""
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=False, reason="unreachable")
    _forbid_ssh(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        tid = _make_ready(
            conn, "local-marker-pinned", body=_marker_body(extra="ACER-LOCAL: yes\n"), priority=10,
        )
        _seed_prior_spawn(conn, tid)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert res.acer_overflow_routed == [] and res.acer_overflow_deferred == []
        assert _events(conn, tid, "acer_overflow_deferred") == []
        assert kb.get_task(conn, tid).status == "running"


def test_overflow_deferral_is_backpressure_not_dispatcher_stuck():
    """A queue held by acer_overflow deferrals must not be reported as stuck."""
    from hermes_cli import kanban_dispatch_health as kdh

    result = kb.DispatchResult(acer_overflow_deferred=["t1"], ready_queued=1)
    health = kdh.assess_tick([result], ready_pending=True)
    assert health.kind == "held"
    assert health.held_back == "acer_overflow_deferred=1"
    tracker = kdh.DispatcherHealthTracker()
    warning = None
    for tick in range(kdh.HEALTH_WINDOW):
        warning = tracker.observe(health, now=1000 + tick)
    assert warning is not None
    assert "kanban dispatcher backpressure" in warning
    assert "acer_overflow_deferred=1" in warning
    assert "dispatcher stuck" not in warning
