"""Dispatcher health (capacity vs stuck) composed with Stage 3 dynamic Acer overflow.

Dispatcher hygiene adds ``DispatchResult.capacity_blocked`` / ``skipped_per_profile_limits``
/ ``ready_queued`` and the reversible ``kanban.max_in_progress_per_profile_overrides`` map.
Stage 3 overflow adds routed slots only when eligible and available.  These tests pin the
two together in both operator modes: with overflow absent/false the global cap reads as
capacity backpressure (never "stuck"); with overflow enabled an available Acer turns a
base-capped tick into a routed spawn with no capacity hold, an unavailable/cap-full one
still reports ``capacity_blocked``, and a per-profile override stacks with the overflow
per-profile headroom for eligible roles only.

Hermetic: temp HERMES_HOME / kanban home, temp ssh key (0600), stubbed ``subprocess.run``
and ``_system_memory_sample``; no real ssh, no acer-run binary, no Acer host.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_acer_overflow as acer_overflow
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_dispatch_health as kdh
from hermes_cli import kanban_ssh_preflight as preflight

_REMOTE_ROOT = "/srv/hermes-work/kanban"
_OK_SAMPLE = {"mem_total_kib": 8 * 1024 * 1024, "mem_available_kib": 4 * 1024 * 1024}


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def overflow_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / "kanban-home"))
    monkeypatch.setattr(preflight.shutil, "which", lambda _name: "/usr/bin/ssh")
    kb.init_db()
    return home


def _write_profile(home: Path, name: str, terminal: dict[str, str]) -> Path:
    pdir = home / "profiles" / name
    pdir.mkdir(parents=True, exist_ok=True)
    lines = ["terminal:"] + [f'  {key}: "{value}"' for key, value in terminal.items()]
    (pdir / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pdir


def _make_key(tmp_path: Path, name: str = "acer_worker") -> Path:
    key = tmp_path / name
    key.write_text("KEY\n", encoding="utf-8")
    key.chmod(0o600)
    return key


def _acer_profile(home: Path, tmp_path: Path, **overrides: str) -> Path:
    key = overrides.pop("key", None) or _make_key(tmp_path)
    terminal = {
        "backend": "ssh",
        "ssh_host": "127.0.0.1",
        "ssh_port": "22222",
        "ssh_user": "hermes-runner",
        "ssh_key": str(key),
        "ssh_sync_files": "false",
        "ssh_passthrough_env": "false",
        "ssh_remote_workspace_root": _REMOTE_ROOT,
        "ssh_unreachable_fallback": "local",
    }
    terminal.update(overrides)
    _write_profile(home, "acer-worker", terminal)
    return key


def _subject_profile(home: Path, name: str = "builder") -> Path:
    return _write_profile(home, name, {"backend": "local"})


def _overflow_block(**overrides):
    block = {
        "enabled": True,
        "roles": ["builder", "scout"],
        "global_slots": 1,
        "per_profile_slots": 1,
        "max_concurrent_acer_cards": 1,
        "probe_ttl_seconds": 60,
        "probe_backoff_max_seconds": 600,
        "probe_timeout_seconds": 4,
        "min_mem_available_mb": 1024,
        "ssh_profile": "acer-worker",
        "state_file": "~/.hermes/state/acer-overflow/availability.json",
        # Stage 4 changed the defaults (pi_first, LAN-first endpoint order, admission
        # lease, Acer capacity gates). These tests pin the Stage 3 overflow + dispatcher
        # hygiene composition, so select Stage 3 routing explicitly.
        "pi_first": False,
        "endpoint_order": ["tunnel"],
        "admission_lock": False,
        "acer_min_mem_available_mb": 0,
        "acer_max_load_per_core": 0.0,
    }
    block.update(overrides)
    return block


def _kanban(acer_overflow="default", **overrides):
    cfg = {
        "max_in_progress": 4,
        "max_in_progress_per_profile": 2,
        "default_assignee": "",
        "review_dispatch": True,
    }
    if acer_overflow != "default":
        cfg["acer_overflow"] = acer_overflow
    cfg.update(overrides)
    return cfg


def _set_config(monkeypatch, kanban: dict) -> None:
    import hermes_cli.config as cfgmod

    monkeypatch.setattr(cfgmod, "load_config_readonly", lambda: {"kanban": kanban})


def _ok_memory(monkeypatch) -> None:
    value = dict(_OK_SAMPLE)
    monkeypatch.setattr(kbd, "_system_memory_sample", lambda: value)


def _state_path(home: Path) -> Path:
    return home / "state" / "acer-overflow" / "availability.json"


def _seed_availability(
    home: Path, *, available=True, ttl=3600, disarmed=False, reason="", failures=0,
    endpoint="tunnel", host="127.0.0.1", port=22222,
):
    """Seed a schema-2 availability row (Stage 4 pins routed cards to the cached endpoint)."""
    now = int(time.time())
    path = _state_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({
            "schema": 2,
            "available": available, "checked_at": now, "expires_at": now + ttl,
            "endpoint": endpoint if available else "",
            "host": host if available else "",
            "port": port if available else 0,
            "reason": reason, "disarmed": disarmed, "failures": failures,
            "mem_avail_mb": 4096, "load1": 0.5, "nproc": 4,
            "admission_lock_free": True, "slice_present": True, "bus_present": True,
        }) + "\n",
        encoding="utf-8",
    )
    path.chmod(0o600)
    return path


def _fake_ssh(*, probe=(0, "ACER_SSH_OK\n", ""), preflight_result=(0, "ACER_SSH_OK\n", ""), calls=None):
    def _run(argv, **_kwargs):
        if calls is not None:
            calls.append(list(argv))
        rc, out, err = preflight_result if "mkdir -p" in (argv[-1] if argv else "") else probe
        return subprocess.CompletedProcess(argv, rc, out, err)

    return _run


def _forbid_ssh(monkeypatch) -> None:
    def _forbidden(argv, **_kwargs):
        raise AssertionError(f"unexpected ssh invocation: {argv!r}")

    monkeypatch.setattr(acer_overflow.subprocess, "run", _forbidden)


def _fake_default_spawn(monkeypatch):
    spawns: list[tuple[str, str]] = []

    def _spawn(task, workspace, *, board=None):
        spawns.append((task.id, str(workspace)))
        return 4343

    monkeypatch.setattr(kbd, "_default_spawn", _spawn)
    return spawns


def _marker_body(extra: str = "") -> str:
    return f"work the task\nACER-ELIGIBLE: yes\n{extra}"


def _make_ready(conn, title: str, assignee: str = "builder", body: str | None = None) -> str:
    return kb.create_task(
        conn, title=title, body=body, assignee=assignee, workspace_kind="scratch",
    )


def _running_task(conn, assignee: str) -> str:
    tid = kb.create_task(conn, title=f"busy-{assignee}", assignee=assignee, workspace_kind="scratch")
    claimed = kb.claim_task(conn, tid)
    assert claimed is not None
    return tid


# ---------------------------------------------------------------------------
# Global cap saturation: capacity class with or without overflow
# ---------------------------------------------------------------------------


def test_global_cap_saturation_with_overflow_disabled_is_capacity_not_stuck(
    overflow_home, all_assignees_spawnable, monkeypatch,
):
    _subject_profile(overflow_home, "builder")
    _set_config(monkeypatch, _kanban(max_in_progress=2, max_in_progress_per_profile=2))
    _ok_memory(monkeypatch)
    _forbid_ssh(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        _running_task(conn, "alice")
        _running_task(conn, "carol")
        tid = _make_ready(conn, "eligible-disabled", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == []
        assert res.capacity_blocked == "max_in_progress 2/2"
        assert res.ready_queued == 1
        assert res.acer_overflow_routed == [] and res.acer_overflow_deferred == []
        health = kdh.assess_tick([res], ready_pending=True)
        assert health.kind == "capacity"
        assert health.capacity_block == "max_in_progress 2/2"
        assert health.queued == 1
        assert kb.get_task(conn, tid).status == "ready"
    assert not _state_path(overflow_home).exists()


def test_overflow_unavailable_reports_capacity_blocked(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _subject_profile(overflow_home, "builder")
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(), max_in_progress=2,
                                    max_in_progress_per_profile=2))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=False, ttl=3600, reason="probe-timeout")
    _forbid_ssh(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        _running_task(conn, "alice")
        _running_task(conn, "carol")
        tid = _make_ready(conn, "eligible-unavailable", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == []
        assert res.capacity_blocked == "max_in_progress 2/2"
        assert res.ready_queued == 1
        assert res.acer_overflow_routed == []
        assert kb.get_task(conn, tid).status == "ready"
        health = kdh.assess_tick([res], ready_pending=True)
        assert health.kind == "capacity"
        assert health.capacity_block == "max_in_progress 2/2"


def test_overflow_available_slot_clears_capacity_block_and_routes(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _subject_profile(overflow_home, "builder")
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(), max_in_progress=2,
                                    max_in_progress_per_profile=2))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    ssh_calls: list[list[str]] = []
    monkeypatch.setattr(acer_overflow.subprocess, "run", _fake_ssh(calls=ssh_calls))
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        _running_task(conn, "alice")
        _running_task(conn, "carol")
        tid = _make_ready(conn, "eligible-routed", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert res.acer_overflow_routed == [tid]
        assert res.capacity_blocked is None  # the routed slot answered the base cap
        assert len(ssh_calls) == 1
        health = kdh.assess_tick([res], ready_pending=True)
        assert health.kind == "ok"
        assert health.capacity_block is None


# ---------------------------------------------------------------------------
# Per-profile override stacks with the overflow per-profile headroom
# ---------------------------------------------------------------------------


def test_per_profile_override_cap_reads_as_capacity_with_overflow_disabled(
    overflow_home, all_assignees_spawnable, monkeypatch,
):
    _subject_profile(overflow_home, "builder")
    _set_config(monkeypatch, _kanban(
        max_in_progress=10, max_in_progress_per_profile=2,
        max_in_progress_per_profile_overrides={"builder": 3},
    ))
    _ok_memory(monkeypatch)
    _forbid_ssh(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(3):
            _running_task(conn, "builder")
        tid = _make_ready(conn, "builder-capped")
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == []
        assert res.skipped_per_profile_capped == [(tid, "builder", 3)]
        assert res.skipped_per_profile_limits == {"builder": 3}
        assert res.capacity_blocked is None
        assert res.ready_queued == 1
        health = kdh.assess_tick([res], ready_pending=True)
        assert health.kind == "capacity"
        assert health.saturation == (kdh.ProfileSaturation("builder", 3, 3, 1),)
    assert not _state_path(overflow_home).exists()


def test_per_profile_override_plus_overflow_headroom_routes_eligible_builder(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _subject_profile(overflow_home, "builder")
    _set_config(monkeypatch, _kanban(
        acer_overflow=_overflow_block(), max_in_progress=10, max_in_progress_per_profile=2,
        max_in_progress_per_profile_overrides={"builder": 3},
    ))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    ssh_calls: list[list[str]] = []
    monkeypatch.setattr(acer_overflow.subprocess, "run", _fake_ssh(calls=ssh_calls))
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(3):
            _running_task(conn, "builder")
        tid = _make_ready(conn, "builder-overflow-headroom", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        # override 3 + overflow per_profile_extra 1 = 4: the 4th builder slot is the routed one.
        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert res.acer_overflow_routed == [tid]
        assert res.skipped_per_profile_capped == []
        assert res.skipped_per_profile_limits == {}
        assert res.capacity_blocked is None
        assert len(ssh_calls) == 1
        health = kdh.assess_tick([res], ready_pending=True)
        assert health.kind == "ok"


def test_per_profile_override_plus_overflow_headroom_still_caps_at_four(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _subject_profile(overflow_home, "builder")
    _set_config(monkeypatch, _kanban(
        acer_overflow=_overflow_block(), max_in_progress=10, max_in_progress_per_profile=2,
        max_in_progress_per_profile_overrides={"builder": 3},
    ))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    _forbid_ssh(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "builder")
        tid = _make_ready(conn, "builder-overflow-capped", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == []
        assert res.acer_overflow_routed == []
        assert res.skipped_per_profile_capped == [(tid, "builder", 4)]
        assert res.skipped_per_profile_limits == {"builder": 4}
        assert res.ready_queued == 1
        health = kdh.assess_tick([res], ready_pending=True)
        assert health.kind == "capacity"
        assert health.saturation == (kdh.ProfileSaturation("builder", 4, 4, 1),)


# ---------------------------------------------------------------------------
# Explicit opt-in routing gate + live overflow telemetry (2026-12-29 audit)
# ---------------------------------------------------------------------------

_REPO_REFERENCE_PROSE = (
    "Read /home/juozas/.hermes/hermes-agent/hermes_cli/kanban_dispatch_health.py and "
    "~/.hermes/hermes-agent/apps/docs/content/en/user-guide/features/kanban.md for context.\n"
)


def _deferred_log_payloads(caplog) -> list[dict]:
    return [
        json.loads(record.getMessage().split(" ", 1)[1])
        for record in caplog.records
        if record.getMessage().startswith("acer_overflow_deferred ")
    ]


def test_ineligible_repo_path_card_is_deferred_and_warning_reports_live_state(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch, caplog,
):
    """Audit failing case: Acer available, card ineligible -> deferred log + live warning."""
    _acer_profile(overflow_home, tmp_path)
    _subject_profile(overflow_home, "builder")
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(), max_in_progress=2,
                                    max_in_progress_per_profile=2))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    _forbid_ssh(monkeypatch)  # ineligible card must never reach the Acer preflight
    spawns = _fake_default_spawn(monkeypatch)
    caplog.set_level(logging.INFO, logger="hermes_cli.kanban_acer_overflow")

    with kbc.connect_closing() as conn:
        _running_task(conn, "alice")
        _running_task(conn, "carol")
        tid = _make_ready(conn, "repo-path-plain", body="ACER-ELIGIBLE: yes\n" + _REPO_REFERENCE_PROSE)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == []
        assert res.acer_overflow_routed == []
        assert kb.get_task(conn, tid).status == "ready"
        # Live planner state, not a hardcoded "no overflow target": Acer is available, the
        # single candidate is ineligible, nothing was routed.
        assert res.overflow is not None
        assert res.overflow.enabled is True and res.overflow.available is True
        assert res.overflow.reason == "tunnel"
        assert res.overflow.eligible_ready == 0 and res.overflow.ineligible_ready == 1
        assert res.overflow.routed_this_tick == 0
        assert res.capacity_blocked == "max_in_progress 2/2"
        health = kdh.assess_tick([res], ready_pending=True)
        assert health.kind == "capacity"
        warning = kdh.format_capacity_warning(health, 3)
        assert "overflow: enabled=true available=true reason=tunnel" in warning
        assert "eligible_ready=0 ineligible_ready=1" in warning
        assert "headroom=1 overflow_room=1 tick_routed=0" in warning
        assert "deferred=deny-token:~/.hermes/hermes-agent=1" in warning
        assert "Overflow target: none" not in warning

    payloads = _deferred_log_payloads(caplog)
    assert len(payloads) == 1, payloads
    assert payloads[0]["task_id"] == tid
    assert payloads[0]["eligible"] is False
    assert payloads[0]["reason"] == "deny-token:~/.hermes/hermes-agent"
    assert payloads[0]["plan_reason"] == "tunnel"


def test_opted_in_remote_card_is_routed_when_pi_builder_saturated(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch, caplog,
):
    """Positive control: the explicit remote opt-in routes the same repo-path card."""
    _acer_profile(overflow_home, tmp_path)
    _subject_profile(overflow_home, "builder")
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(), max_in_progress=2,
                                    max_in_progress_per_profile=2))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    ssh_calls: list[list[str]] = []
    monkeypatch.setattr(acer_overflow.subprocess, "run", _fake_ssh(calls=ssh_calls))
    spawns = _fake_default_spawn(monkeypatch)
    caplog.set_level(logging.INFO, logger="hermes_cli.kanban_acer_overflow")

    with kbc.connect_closing() as conn:
        _running_task(conn, "alice")
        _running_task(conn, "carol")
        tid = _make_ready(
            conn, "repo-path-opt-in", body="ACER-ELIGIBLE: remote\n" + _REPO_REFERENCE_PROSE,
        )
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert res.acer_overflow_routed == [tid]
        assert res.capacity_blocked is None
        assert len(ssh_calls) == 1
        assert res.overflow.eligible_ready == 1 and res.overflow.ineligible_ready == 0
        assert res.overflow.routed_this_tick == 1
        health = kdh.assess_tick([res], ready_pending=True)
        assert health.kind == "ok"

    assert _deferred_log_payloads(caplog) == []


def test_opted_in_card_with_hard_deny_token_stays_deferred(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch, caplog,
):
    """Opt-in never relaxes a host/control-plane deny token; the refusal is logged."""
    _acer_profile(overflow_home, tmp_path)
    _subject_profile(overflow_home, "builder")
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(), max_in_progress=2,
                                    max_in_progress_per_profile=2))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    _forbid_ssh(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)
    caplog.set_level(logging.INFO, logger="hermes_cli.kanban_acer_overflow")

    with kbc.connect_closing() as conn:
        _running_task(conn, "alice")
        _running_task(conn, "carol")
        tid = _make_ready(
            conn, "remote-hard-deny",
            body="ACER-ELIGIBLE: remote\nrun systemctl --user restart hermes-gateway\n",
        )
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == []
        assert res.acer_overflow_routed == []
        assert kb.get_task(conn, tid).status == "ready"

    payloads = _deferred_log_payloads(caplog)
    assert len(payloads) == 1, payloads
    assert payloads[0]["task_id"] == tid
    assert payloads[0]["reason"] == "deny-token:systemctl"
