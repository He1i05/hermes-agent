"""The gateway change-watcher ticks at 1.0 s and runs skin/approval polls every second pass.

D2 I8 of the Pi4 host-governance contract: at a 0.5 s tick the change-watcher thread
(hermes-change-watcher) held 20.8% of the gateway's CPU, half of it the per-profile skin and
approval-mode reads.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tui_gateway import change_watcher

CALL_NAMES = (
    "_broadcast_skin_if_changed",
    "_push_approval_mode_changes",
    "_broadcast_watched_changes",
    "_wake_room_drivers",
)


def _record(monkeypatch, calls: list[str]) -> None:
    for name in CALL_NAMES:
        monkeypatch.setattr(change_watcher, name, lambda n=name: calls.append(n))


def test_watcher_pass_runs_skin_and_approval_every_second_pass(monkeypatch) -> None:
    calls: list[str] = []
    _record(monkeypatch, calls)

    change_watcher._watcher_pass(1)
    change_watcher._watcher_pass(2)
    change_watcher._watcher_pass(3)

    assert calls == [
        "_broadcast_watched_changes", "_wake_room_drivers",
        "_broadcast_skin_if_changed", "_push_approval_mode_changes",
        "_broadcast_watched_changes", "_wake_room_drivers",
        "_broadcast_watched_changes", "_wake_room_drivers",
    ]


def test_watcher_loop_sleeps_one_second_per_tick(monkeypatch) -> None:
    calls: list[str] = []
    _record(monkeypatch, calls)
    sleeps: list[float] = []
    started = []

    monkeypatch.setattr(change_watcher, "_skin_watcher_started", False)
    monkeypatch.setattr(change_watcher, "_note_skin_broadcast", lambda: None)
    monkeypatch.setattr(change_watcher, "_model_catalog_sig", dict)

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) > 3:  # three full ticks, then end the loop
            raise SystemExit

    monkeypatch.setattr(change_watcher.time, "sleep", fake_sleep)
    monkeypatch.setattr(
        change_watcher.threading,
        "Thread",
        lambda target, **kwargs: SimpleNamespace(start=lambda: started.append(target)),
    )

    change_watcher._ensure_skin_watcher()
    with pytest.raises(SystemExit):
        started[0]()

    assert sleeps == [1.0, 1.0, 1.0, 1.0], sleeps
    assert calls == [
        "_broadcast_watched_changes", "_wake_room_drivers",
        "_broadcast_skin_if_changed", "_push_approval_mode_changes",
        "_broadcast_watched_changes", "_wake_room_drivers",
        "_broadcast_watched_changes", "_wake_room_drivers",
    ]
