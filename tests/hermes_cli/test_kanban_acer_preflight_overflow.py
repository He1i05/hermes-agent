"""Acer availability preflight composed with Stage 3 dynamic Acer overflow.

The availability preflight/keep-awake lease targets an *Acer-bound* worker profile
(``terminal.ssh_host``/``ssh_port`` on the Acer bridge); dynamic overflow routes an
eligible ``builder``/``scout`` card through the ``acer-worker`` terminal scope while
keeping the assignee's own profile.  These tests pin the composition in both operator
modes: with ``kanban.acer_overflow`` absent/false the availability preflight behaves
exactly as designed and never probes for a local assignee; with it enabled a routed
card still gets the overflow preflight + ``acer_overflow_spawn`` event while the
Acer availability gate only runs for an Acer-bound assignee profile.

Hermetic: temp HERMES_HOME / kanban home, temp ssh key (0600), stubbed ``acer-run``
and stubbed ``subprocess.run``; no real ssh, no acer-run binary, no Acer host.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_acer_overflow as acer_overflow
from hermes_cli import kanban_acer_preflight as acer_preflight
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_ssh_preflight as preflight

_REMOTE_ROOT = "/srv/hermes-work/kanban"
_OK_SAMPLE = {"mem_total_kib": 8 * 1024 * 1024, "mem_available_kib": 4 * 1024 * 1024}
_AVAILABLE_JSON = json.dumps({
    "endpoint": "tunnel",
    "lease_active": "no",
    "lease_pids": "",
    "lock_free": "yes",
    "idle_timer": "enabled/active",
    "battery_status": "Charging",
    "mem_avail_mb": "5200",
    "active_units": "",
})
_LEASE_JSON = json.dumps({
    "lease_pid": "5151",
    "lease_seconds": "10800",
    "lease_minutes": "180",
    "endpoint": "tunnel",
})
_REAL_DISARMED_STDERR = "acer-run: lease failed: disarmed=yes\n"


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
        # lease, Acer capacity gates). These tests pin the Stage 3 composition with the
        # Acer availability/hygiene gate, so select the Stage 3 routing explicitly.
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


def _install_acer(monkeypatch, handler):
    """Stub ``acer-run`` for the availability preflight gate; records calls."""
    calls: list[list[str]] = []

    def _run_acer(binary: str, args: list[str], *, timeout: float):
        calls.append(list(args))
        returncode, stdout, stderr = handler(list(args))
        return subprocess.CompletedProcess([binary, *args], returncode, stdout, stderr)

    monkeypatch.setattr(acer_preflight, "find_acer_run", lambda: "/usr/bin/acer-run")
    monkeypatch.setattr(acer_preflight, "_run_acer", _run_acer)
    return calls


def _forbid_acer_run(monkeypatch):
    calls: list[list[str]] = []

    def _run_acer(binary: str, args: list[str], *, timeout: float):
        calls.append(list(args))
        raise AssertionError(f"acer-run must not run for this card: {args!r}")

    monkeypatch.setattr(acer_preflight, "find_acer_run", lambda: "/usr/bin/acer-run")
    monkeypatch.setattr(acer_preflight, "_run_acer", _run_acer)
    return calls


def _fake_default_spawn(monkeypatch):
    spawns: list[tuple[str, str]] = []

    def _spawn(task, workspace, *, board=None):
        spawns.append((task.id, str(workspace)))
        return 4343

    monkeypatch.setattr(kbd, "_default_spawn", _spawn)
    return spawns


def _events(conn, task_id: str, kind: str) -> list[dict]:
    rows = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
        (task_id, kind),
    ).fetchall()
    return [json.loads(row["payload"] or "{}") for row in rows]


def _marker_body(extra: str = "") -> str:
    return f"work the task\nACER-ELIGIBLE: yes\n{extra}"


def _make_ready(conn, title: str, assignee: str = "builder", body: str | None = None) -> str:
    return kb.create_task(
        conn, title=title, body=body, assignee=assignee, workspace_kind="scratch",
    )


# ---------------------------------------------------------------------------
# Default-off: availability preflight is untouched and local cards never probe
# ---------------------------------------------------------------------------


def test_acer_bound_assignee_preflight_unchanged_when_overflow_default_off(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban())
    _ok_memory(monkeypatch)
    acer_calls = _install_acer(
        monkeypatch,
        lambda args: (0, _LEASE_JSON, "") if args[0] == "lease" else (0, _AVAILABLE_JSON, ""),
    )
    monkeypatch.setattr(kbd, "ssh_preflight_gate", lambda *_a, **_k: True)
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "acer-bound", assignee="acer-worker")
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert acer_calls == [["status", "--json"], ["lease", "--minutes", "180", "--json"]]
        events = _events(conn, tid, "acer_preflight")
        assert len(events) == 1
        assert events[0]["action"] == "acer"
        assert events[0]["lease"]["lease_pid"] == "5151"
        assert _events(conn, tid, "acer_fallback_local") == []
        # Overflow stays completely out of the tick when disabled.
        assert res.acer_overflow_routed == [] and res.acer_overflow_deferred == []
        assert _events(conn, tid, "acer_overflow_spawn") == []
        assert _events(conn, tid, "acer_overflow_deferred") == []
        assert res.capacity_blocked is None
    assert not _state_path(overflow_home).exists()


def test_overflow_disabled_eligible_card_skips_acer_gate_and_spawns_local(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _subject_profile(overflow_home, "builder")
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(enabled=False)))
    _ok_memory(monkeypatch)
    _forbid_ssh(monkeypatch)
    acer_calls = _forbid_acer_run(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "eligible-disabled", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert acer_calls == []
        assert _events(conn, tid, "acer_preflight") == []
        assert _events(conn, tid, "acer_fallback_local") == []
        assert res.acer_overflow_routed == [] and res.acer_overflow_deferred == []
        assert _events(conn, tid, "acer_overflow_spawn") == []
    assert not _state_path(overflow_home).exists()


# ---------------------------------------------------------------------------
# Enabled: overflow routing and the availability gate stay orthogonal
# ---------------------------------------------------------------------------


def test_overflow_enabled_routed_builder_card_skips_acer_availability_gate(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _subject_profile(overflow_home, "builder")
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    ssh_calls: list[list[str]] = []
    monkeypatch.setattr(acer_overflow.subprocess, "run", _fake_ssh(calls=ssh_calls))
    acer_calls = _forbid_acer_run(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "routed-builder", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert res.acer_overflow_routed == [tid]
        events = _events(conn, tid, "acer_overflow_spawn")
        assert len(events) == 1
        assert events[0]["remote_workspace"] == f"{_REMOTE_ROOT}/{tid}"
        # The assignee profile is local: the Acer availability gate and the acer-run
        # lease never run for an overflow-routed builder card.
        assert acer_calls == []
        assert _events(conn, tid, "acer_preflight") == []
        assert _events(conn, tid, "acer_fallback_local") == []
        # Only the overflow per-card ssh preflight ran (mkdir of the mapped workspace).
        assert len(ssh_calls) == 1
        assert ssh_calls[0][-1] == f"printf ACER_SSH_OK && mkdir -p -- {_REMOTE_ROOT}/{tid}"


def test_overflow_enabled_disarmed_acer_refuses_acer_bound_assignee_without_fallback(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    _install_acer(
        monkeypatch,
        lambda args: (1, "", _REAL_DISARMED_STDERR)
        if args[0] == "lease" else (0, _AVAILABLE_JSON, ""),
    )
    monkeypatch.setattr(
        kbd, "ssh_preflight_gate",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not run SSH preflight")),
    )
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "acer-bound-disarmed", assignee="acer-worker")
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == []
        assert res.acer_overflow_routed == [] and res.acer_overflow_deferred == []
        assert _events(conn, tid, "acer_fallback_local") == []
        assert _events(conn, tid, "acer_preflight") == []
        assert _events(conn, tid, "acer_overflow_spawn") == []
        failed = _events(conn, tid, "spawn_failed")
        assert len(failed) == 1
        assert failed[0]["error"] == (
            "acer preflight: Acer is disarmed (loaner mode); refusing Acer work"
        )


def test_overflow_enabled_acer_bound_assignee_leases_and_is_never_routed(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    ssh_calls: list[list[str]] = []
    monkeypatch.setattr(acer_overflow.subprocess, "run", _fake_ssh(calls=ssh_calls))
    acer_calls = _install_acer(
        monkeypatch,
        lambda args: (0, _LEASE_JSON, "") if args[0] == "lease" else (0, _AVAILABLE_JSON, ""),
    )
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "acer-bound-routed-off", assignee="acer-worker")
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert acer_calls == [["status", "--json"], ["lease", "--minutes", "180", "--json"]]
        assert len(_events(conn, tid, "acer_preflight")) == 1
        # An Acer-bound assignee is not an overflow role: no routing proof, no probe.
        assert res.acer_overflow_routed == [] and res.acer_overflow_deferred == []
        assert _events(conn, tid, "acer_overflow_spawn") == []
        assert len(ssh_calls) == 1
        assert ssh_calls[0][-1] == f"printf ACER_SSH_OK && mkdir -p -- {_REMOTE_ROOT}/{tid}"
