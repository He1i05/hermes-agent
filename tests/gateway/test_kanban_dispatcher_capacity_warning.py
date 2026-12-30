"""Dispatcher slot saturation is capacity/backpressure, not "dispatcher stuck".

Drives the real gateway watcher loop with a stub dispatcher that returns a
builder-at-cap tick (2/2 active, scout idle) and a truly stuck tick (ready work
present, no spawn, no progress, no known hold).
"""

from __future__ import annotations

import asyncio
import logging
import os

from gateway import kanban_watchers as kw
from gateway import kanban_watchers_dispatcher as kwd
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli.config import load_config
from hermes_cli.kanban_acer_overflow import OverflowTickSummary


def _home(tmp_path, monkeypatch, text):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg_path = home / "config.yaml"
    cfg_path.write_text(text, encoding="utf-8")
    return cfg_path


def _write(cfg_path, text):
    cfg_path.write_text(text, encoding="utf-8")
    st = os.stat(cfg_path)
    os.utime(cfg_path, (st.st_atime, st.st_mtime + 5))


def _run_watcher(monkeypatch, tmp_path, make_result, *, ticks=6):
    _home(tmp_path, monkeypatch, "kanban:\n  max_in_progress: 4\n  max_in_progress_per_profile: 2\n")
    kanban_cfg = load_config().get("kanban", {})
    count = {"n": 0}

    class _StubDispatcher(kwd._KanbanDispatcher):
        def __init__(self, _kb, _settings):
            self.settings = _settings

        def refresh_caps(self, _load_config):
            return None

        def auto_decompose_tick(self, _per_tick):
            return 0

        def ready_nonempty(self):
            return True

        def tick_once(self):
            count["n"] += 1
            if count["n"] >= ticks:
                runner._running = False
            return [("default", make_result())]

    monkeypatch.setattr(kw, "_KanbanDispatcher", _StubDispatcher)
    monkeypatch.setattr(kw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(kw, "_resolve_auto_decompose_settings", lambda _lc: (False, 0))
    monkeypatch.setattr(kw, "_log_spawn_results", lambda _results: False)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(kw.asyncio, "sleep", lambda _s: real_sleep(0))

    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._kanban_dispatcher_boot = lambda: (load_config, kb, kanban_cfg)
    runner._release_kanban_dispatcher_lock = lambda: None

    async def _no_wait(interval):
        return None

    runner._sleep_between_ticks = _no_wait
    asyncio.run(runner._kanban_dispatcher_watcher())


def test_builder_2_of_2_with_scout_idle_emits_capacity_warning_not_stuck(tmp_path, monkeypatch, caplog):
    result = kb.DispatchResult(
        skipped_per_profile_capped=[("t1", "builder", 2), ("t2", "builder", 2), ("t3", "builder", 2)],
        skipped_per_profile_limits={"builder": 2},
        ready_queued=3,
    )
    caplog.set_level(logging.WARNING, logger="gateway.run")
    _run_watcher(monkeypatch, tmp_path, lambda: result)

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    capacity = [msg for msg in warnings if "capacity saturated" in msg]
    assert len(capacity) == 1, warnings
    msg = capacity[0]
    assert "builder 2/2 active (3 queued)" in msg
    assert "queued=3" in msg
    # No overflow planner ran for a stub result: the warning says so instead of claiming
    # a hardcoded "Overflow target: none (cap-only ...)".
    assert "overflow: not-evaluated" in msg
    assert "Overflow target: none" not in msg
    assert "cap-only" not in msg
    assert "dispatcher stuck" not in msg
    assert "profile-health failure" in msg  # says it is NOT one


def test_capacity_warning_reports_live_overflow_state_not_hardcoded_constant(
    tmp_path, monkeypatch, caplog,
):
    """Failing case: unavailable/ineligible reports the real reason; old constant is gone."""
    result = kb.DispatchResult(
        skipped_per_profile_capped=[("t1", "builder", 2), ("t2", "builder", 2)],
        skipped_per_profile_limits={"builder": 2},
        ready_queued=2,
        overflow=OverflowTickSummary(
            enabled=True, available=False, reason="probe-timeout",
            eligible_ready=1, ineligible_ready=1,
            routed_limit=1, routed_running=0, routed_headroom=0,
            overflow_room=0, routed_this_tick=0,
        ),
    )
    caplog.set_level(logging.WARNING, logger="gateway.run")
    _run_watcher(monkeypatch, tmp_path, lambda: result)

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    capacity = [msg for msg in warnings if "capacity saturated" in msg]
    assert len(capacity) == 1, warnings
    msg = capacity[0]
    assert "overflow: enabled=true available=false reason=probe-timeout" in msg
    assert "routed=0/1" in msg
    assert "eligible_ready=1 ineligible_ready=1" in msg
    assert "headroom=0" in msg
    assert "Overflow target: none" not in msg
    assert "cap-only" not in msg
    assert "dispatcher stuck" not in msg


def test_capacity_warning_reports_available_eligible_routed_headroom(
    tmp_path, monkeypatch, caplog,
):
    """Positive control: live available state surfaces eligible/routed/headroom counts."""
    result = kb.DispatchResult(
        skipped_per_profile_capped=[("t1", "builder", 2)],
        skipped_per_profile_limits={"builder": 2},
        ready_queued=1,
        overflow=OverflowTickSummary(
            enabled=True, available=True, reason="lan",
            eligible_ready=1, ineligible_ready=0,
            routed_limit=1, routed_running=1, routed_headroom=0,
            overflow_room=0, routed_this_tick=0,
        ),
    )
    caplog.set_level(logging.WARNING, logger="gateway.run")
    _run_watcher(monkeypatch, tmp_path, lambda: result)

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    capacity = [msg for msg in warnings if "capacity saturated" in msg]
    assert len(capacity) == 1, warnings
    msg = capacity[0]
    assert "overflow: enabled=true available=true reason=lan" in msg
    assert "routed=1/1" in msg
    assert "eligible_ready=1" in msg
    assert "headroom=0" in msg
    assert "Overflow target: none" not in msg
    assert "dispatcher stuck" not in msg


def test_no_progress_tick_still_emits_dispatcher_stuck(tmp_path, monkeypatch, caplog):
    result = kb.DispatchResult(ready_queued=1)
    caplog.set_level(logging.WARNING, logger="gateway.run")
    _run_watcher(monkeypatch, tmp_path, lambda: result)

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    stuck = [msg for msg in warnings if "kanban dispatcher stuck" in msg]
    assert len(stuck) == 1, warnings
    assert "no dispatcher progress" in stuck[0]
    assert "Check profile health" in stuck[0]
    assert "capacity saturated" not in stuck[0]


def test_max_spawn_zero_emits_paused_warning_not_capacity(tmp_path, monkeypatch, caplog):
    result = kb.DispatchResult(spawning_paused="max_spawn=0", ready_queued=4)
    caplog.set_level(logging.WARNING, logger="gateway.run")
    _run_watcher(monkeypatch, tmp_path, lambda: result)

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1, warnings
    msg = warnings[0]
    assert "PAUSED" in msg
    assert "max_spawn=0" in msg
    assert "queued=4" in msg
    assert "hermes config set kanban.max_spawn" in msg
    assert "capacity saturated" not in msg
    assert "dispatcher stuck" not in msg
    assert "max_in_progress_per_profile" not in msg


def test_global_cap_saturation_is_capacity_warning(tmp_path, monkeypatch, caplog):
    result = kb.DispatchResult(capacity_blocked="max_in_progress 4/4", ready_queued=2)
    caplog.set_level(logging.WARNING, logger="gateway.run")
    _run_watcher(monkeypatch, tmp_path, lambda: result)

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1, warnings
    assert "capacity saturated" in warnings[0]
    assert "max_in_progress 4/4" in warnings[0]
    assert "queued=2" in warnings[0]
    assert "dispatcher stuck" not in warnings[0]


def test_per_profile_overrides_resolve_and_refresh_live(tmp_path, monkeypatch):
    cfg_path = _home(
        tmp_path,
        monkeypatch,
        "kanban:\n  max_in_progress_per_profile: 2\n"
        "  max_in_progress_per_profile_overrides:\n    builder: 3\n",
    )
    settings = kwd._resolve_dispatcher_settings(load_config().get("kanban", {}), kb)
    dispatcher = kwd._KanbanDispatcher(kb, settings)
    assert settings.max_in_progress_per_profile == 2
    assert settings.max_in_progress_per_profile_overrides == {"builder": 3}

    _write(
        cfg_path,
        "kanban:\n  max_in_progress_per_profile: 2\n"
        "  max_in_progress_per_profile_overrides:\n    builder: 4\n    scout: 1\n",
    )
    dispatcher.refresh_caps(load_config)
    assert settings.max_in_progress_per_profile_overrides == {"builder": 4, "scout": 1}

    # Removing the key reverts to base-only caps; an invalid mapping keeps the last good caps.
    _write(cfg_path, "kanban:\n  max_in_progress_per_profile: 2\n")
    dispatcher.refresh_caps(load_config)
    assert settings.max_in_progress_per_profile_overrides == {}

    _write(
        cfg_path,
        "kanban:\n  max_in_progress_per_profile: 2\n"
        "  max_in_progress_per_profile_overrides:\n    builder: nope\n",
    )
    dispatcher.refresh_caps(load_config)
    assert settings.max_in_progress_per_profile_overrides == {}
