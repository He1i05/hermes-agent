"""Acer availability preflight: status parsing, keep-awake lease and dispatch fallback."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_acer_preflight as acer
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_ssh_preflight as ssh_preflight
from hermes_cli.kanban_acer_preflight import (
    STATE_AVAILABLE,
    STATE_LEASED,
    STATE_OFF,
    STATE_UNAVAILABLE,
    acquire_lease,
    is_acer_profile,
    parse_acer_status,
    release_owned_lease,
)

_REMOTE_ROOT = "/srv/hermes-work/kanban"

_AVAILABLE_JSON = json.dumps({
    "endpoint": "tunnel",
    "endpoint_host": "vaiva-Aspire-S5-371",
    "lease_active": "no",
    "lease_pids": "",
    "lock_free": "yes",
    "idle_timer": "enabled/active",
    "battery_status": "Charging",
    "mem_avail_mb": "5200",
    "active_units": "",
})

_AVAILABLE_TEXT = """endpoint: tunnel (vaiva@127.0.0.1:22222)
arch: x86_64
mem_avail_mb: 5200
battery_capacity: 92
battery_status: Charging
idle_timer: enabled/active
lock_free: yes
lease_active: no
lease_pids: 
active_units: 
"""

_LEASED_JSON = json.dumps({
    "endpoint": "tunnel",
    "lease_active": "yes",
    "lease_pids": "4321",
    "lock_free": "no",
    "idle_timer": "enabled/active",
    "battery_status": "Discharging",
    "mem_avail_mb": "4100",
})

_BUSY_JOB_TEXT = """endpoint: lan (vaiva@192.168.8.231:22)
lock_free: no
lease_active: no
lease_pids: 
active_units: hermes-job-20261220-101010-abcdef12.service
"""

_LEASE_JSON = json.dumps({
    "lease_pid": "5151",
    "lease_seconds": "10800",
    "lease_minutes": "180",
    "endpoint": "tunnel",
})

_OFF_STDERR = "acer: unreachable (lan:unreachable;tunnel:unreachable)\n"
_REAL_DISARMED_STDERR = "acer-run: lease failed: disarmed=yes\n"
_REAL_TRANSPORT_STDERR = "acer-run: lease failed: transport\n"


class _AcerStub:
    """Deterministic ``_run_acer`` replacement keyed on the subcommand."""

    def __init__(self, handler):
        self.handler = handler
        self.calls: list[list[str]] = []

    def __call__(self, binary: str, args: list[str], *, timeout: float):
        self.calls.append(list(args))
        returncode, stdout, stderr = self.handler(list(args))
        return subprocess.CompletedProcess([binary, *args], returncode, stdout, stderr)


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / "kanban-home"))
    kb.init_db()
    return home


def _write_profile(home: Path, name: str, terminal: dict[str, str]) -> Path:
    pdir = home / "profiles" / name
    pdir.mkdir(parents=True, exist_ok=True)
    lines = ["terminal:"] + [f"  {key}: {value}" for key, value in terminal.items()]
    (pdir / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pdir


def _ssh_terminal(**overrides: str) -> dict[str, str]:
    terminal = {
        "backend": "ssh",
        "ssh_host": "127.0.0.1",
        "ssh_port": "22222",
        "ssh_user": "hermes-runner",
        "ssh_key": "/home/juozas/.ssh/acer_worker",
        "ssh_sync_files": "false",
        "ssh_passthrough_env": "false",
        "ssh_remote_workspace_root": _REMOTE_ROOT,
        "ssh_unreachable_fallback": "local",
    }
    terminal.update(overrides)
    return terminal


def _events(conn, task_id: str, kind: str) -> list[dict]:
    rows = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
        (task_id, kind),
    ).fetchall()
    return [json.loads(row["payload"]) for row in rows]


def _task_for_assignee(conn, assignee: str) -> str:
    return kb.create_task(conn, title="card", assignee=assignee)


def _install_acer(monkeypatch, handler) -> _AcerStub:
    stub = _AcerStub(handler)
    monkeypatch.setattr(acer, "find_acer_run", lambda: "/usr/bin/acer-run")
    monkeypatch.setattr(acer, "_run_acer", stub)
    return stub


def _record_spawn(monkeypatch) -> list[tuple]:
    spawned: list[tuple] = []

    def fake_spawn(task, workspace, *, board=None):
        spawned.append((task.id, workspace))
        return 4242

    monkeypatch.setattr(kbd, "_default_spawn", fake_spawn)
    return spawned


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def test_parse_available_json():
    snap = parse_acer_status(0, _AVAILABLE_JSON)
    assert snap.state == STATE_AVAILABLE
    assert snap.reachable is True
    assert snap.endpoint == "tunnel"
    assert snap.lease_active is False
    assert snap.lease_pids == ()
    assert snap.lease_holder == "none"
    assert snap.lease_age_seconds is None
    assert snap.lock_free is True
    assert snap.idle_timer == "enabled/active"
    assert snap.battery_status == "Charging"
    assert snap.mem_avail_mb == 5200
    assert snap.reason == ""


def test_parse_available_text():
    snap = parse_acer_status(0, _AVAILABLE_TEXT)
    assert snap.state == STATE_AVAILABLE
    assert snap.endpoint == "tunnel"
    assert snap.lease_active is False
    assert snap.lock_free is True
    assert snap.mem_avail_mb == 5200


def test_parse_leased_samples():
    leased = parse_acer_status(0, _LEASED_JSON)
    assert leased.state == STATE_LEASED
    assert leased.lease_active is True
    assert leased.lease_pids == ("4321",)
    assert leased.lease_holder == "4321"
    assert leased.lock_free is False
    assert leased.lease_age_seconds is None
    assert "4321" in leased.reason

    text = (
        "endpoint: lan (vaiva@192.168.8.231:22)\n"
        "lease_active: yes\n"
        "lease_pids: 4321,9876\n"
        "lock_free: no\n"
    )
    multi = parse_acer_status(0, text)
    assert multi.state == STATE_LEASED
    assert multi.lease_holder == "4321,9876"
    assert multi.lease_pids == ("4321", "9876")

    busy = parse_acer_status(0, _BUSY_JOB_TEXT)
    assert busy.state == STATE_LEASED
    assert busy.lease_active is False
    assert busy.lock_free is False
    assert "lock_free=no" in busy.reason


def test_parse_off_sample_reports_no_s5_wake():
    snap = parse_acer_status(69, "", _OFF_STDERR)
    assert snap.state == STATE_OFF
    assert snap.reachable is False
    assert "lan:unreachable;tunnel:unreachable" in snap.reason
    assert "no S5 Wake-on-LAN/RTC wake" in snap.reason
    assert "press the power button" in snap.reason


def test_parse_unavailable_samples():
    failed = parse_acer_status(1, "", "acer-run: status failed: Connection refused\n")
    assert failed.state == STATE_UNAVAILABLE
    assert failed.reachable is False
    assert "Connection refused" in failed.reason

    one_endpoint = parse_acer_status(69, "", "acer: unreachable (tunnel:unreachable)\n")
    assert one_endpoint.state == STATE_UNAVAILABLE
    assert "no S5 Wake-on-LAN/RTC wake" in one_endpoint.reason

    empty = parse_acer_status(0, "", "")
    assert empty.state == STATE_UNAVAILABLE
    assert "no parseable fields" in empty.reason

    garbage = parse_acer_status(0, "not a status line\n", "")
    assert garbage.state == STATE_UNAVAILABLE


# ---------------------------------------------------------------------------
# Endpoint matching + lease handling
# ---------------------------------------------------------------------------


def test_is_acer_profile_matches_bridge_only():
    assert is_acer_profile(SimpleNamespace(host="127.0.0.1", port=22222)) is True
    assert is_acer_profile(SimpleNamespace(host="192.168.8.231", port=22)) is True
    assert is_acer_profile(SimpleNamespace(host="127.0.0.1", port=22)) is False
    assert is_acer_profile(SimpleNamespace(host="pi.example.com", port=22)) is False
    assert is_acer_profile(SimpleNamespace(host="", port=22222)) is False


def test_acquire_lease_parses_json_and_clamps(monkeypatch):
    def handler(args):
        assert args[0] == "lease"
        return 0, _LEASE_JSON, ""

    stub = _install_acer(monkeypatch, handler)
    lease = acquire_lease("/usr/bin/acer-run", 180)
    assert lease.acquired is True
    assert lease.pid == "5151"
    assert lease.minutes == 180
    assert lease.seconds == 10800
    assert lease.endpoint == "tunnel"
    assert stub.calls == [["lease", "--minutes", "180", "--json"]]

    clamped = acquire_lease("/usr/bin/acer-run", 9999)
    assert clamped.acquired is True
    assert stub.calls[-1] == ["lease", "--minutes", "720", "--json"]


def test_acquire_lease_parses_text_form(monkeypatch):
    _install_acer(monkeypatch, lambda args: (0, "lease: pid=5151 minutes=180 endpoint=tunnel\n", ""))
    lease = acquire_lease("/usr/bin/acer-run", 180)
    assert lease.acquired is True
    assert lease.pid == "5151"
    assert lease.seconds == 180 * 60


def test_acquire_lease_disarmed_is_refused(monkeypatch):
    _install_acer(
        monkeypatch,
        lambda args: (2, json.dumps({"disarmed": "yes", "endpoint": "tunnel"}), ""),
    )
    lease = acquire_lease("/usr/bin/acer-run", 180)
    assert lease.acquired is False
    assert lease.refused is True
    assert "disarmed" in lease.reason


def test_acquire_lease_legacy_disarmed_shapes_stay_refused(monkeypatch):
    _install_acer(
        monkeypatch,
        lambda args: (0, json.dumps({"disarmed": True, "endpoint": "tunnel"}), ""),
    )
    json_lease = acquire_lease("/usr/bin/acer-run", 180)
    assert json_lease.acquired is False
    assert json_lease.refused is True
    assert "disarmed" in json_lease.reason

    _install_acer(monkeypatch, lambda args: (2, "lease failed: disarmed=yes\n", ""))
    rc2_lease = acquire_lease("/usr/bin/acer-run", 180)
    assert rc2_lease.acquired is False
    assert rc2_lease.refused is True
    assert "disarmed" in rc2_lease.reason


def test_acquire_lease_real_disarmed_cli_shape_is_refused(monkeypatch):
    # Live acer_run.py cmd_lease: remote echoes disarmed=yes and exits 2; the outer
    # CLI prints this to stderr, returns rc 1 and leaves stdout empty.
    _install_acer(monkeypatch, lambda args: (1, "", _REAL_DISARMED_STDERR))
    lease = acquire_lease("/usr/bin/acer-run", 180)
    assert lease.acquired is False
    assert lease.refused is True
    assert "disarmed" in lease.reason


def test_acquire_lease_failure_is_not_refused(monkeypatch):
    _install_acer(monkeypatch, lambda args: (1, "lease_failed=yes\n", ""))
    lease = acquire_lease("/usr/bin/acer-run", 180)
    assert lease.acquired is False
    assert lease.refused is False
    assert "lease failed" in lease.reason


def test_acquire_lease_transport_and_lock_timeout_are_not_refused(monkeypatch):
    _install_acer(monkeypatch, lambda args: (1, "", _REAL_TRANSPORT_STDERR))
    transport = acquire_lease("/usr/bin/acer-run", 180)
    assert transport.acquired is False
    assert transport.refused is False
    assert "transport" in transport.reason

    _install_acer(monkeypatch, lambda args: (1, "", "acer-run: lease failed: lease_failed=yes\n"))
    lock_timeout = acquire_lease("/usr/bin/acer-run", 180)
    assert lock_timeout.acquired is False
    assert lock_timeout.refused is False


def test_release_lease_only_when_our_pid_is_the_sole_holder(monkeypatch):
    lease = acer.AcerLease(
        acquired=True, pid="5151", minutes=180, seconds=10800, endpoint="tunnel",
        binary="/usr/bin/acer-run",
    )

    def shared_holder(args):
        if args[0] == "status":
            return 0, json.dumps({"endpoint": "tunnel", "lease_active": "yes",
                                  "lease_pids": "5151,9999", "lock_free": "no"}), ""
        raise AssertionError(f"release must not run with another holder: {args}")

    shared = _install_acer(monkeypatch, shared_holder)
    outcome = release_owned_lease(lease)
    assert outcome.startswith("skipped:")
    assert "9999" in outcome
    assert shared.calls == [["status", "--json"]]

    def sole_holder(args):
        if args[0] == "status":
            return 0, json.dumps({"endpoint": "tunnel", "lease_active": "yes",
                                  "lease_pids": "5151", "lock_free": "no"}), ""
        assert args == ["lease", "--release"]
        return 0, "released=5151\n", ""

    sole = _install_acer(monkeypatch, sole_holder)
    assert release_owned_lease(lease) == "released"
    assert sole.calls == [["status", "--json"], ["lease", "--release"]]

    already = _install_acer(monkeypatch, lambda args: (0, _AVAILABLE_JSON, ""))
    assert release_owned_lease(lease).startswith("already released")
    assert already.calls == [["status", "--json"]]

    assert release_owned_lease(None) == "no lease acquired"


# ---------------------------------------------------------------------------
# Dispatcher gate
# ---------------------------------------------------------------------------


def test_dispatch_available_acquires_lease_and_spawns_on_acer(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    stub = _install_acer(
        monkeypatch,
        lambda args: (0, _LEASE_JSON, "") if args[0] == "lease" else (0, _AVAILABLE_JSON, ""),
    )
    spawned = _record_spawn(monkeypatch)
    ssh_calls: list[tuple] = []

    def fake_ssh_gate(*args, **kwargs):
        ssh_calls.append((args, kwargs))
        return True

    monkeypatch.setattr(kbd, "ssh_preflight_gate", fake_ssh_gate)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        res = kbd.dispatch_once(conn)

        assert spawned == [(tid, str(kb.workspaces_root() / tid))]
        assert tid in [item[0] for item in res.spawned]
        assert stub.calls == [["status", "--json"], ["lease", "--minutes", "180", "--json"]]
        assert len(ssh_calls) == 1
        events = _events(conn, tid, "acer_preflight")
        assert len(events) == 1
        payload = events[0]
        assert payload["action"] == "acer"
        assert payload["state"] == STATE_AVAILABLE
        assert payload["lease_holder"] == "none"
        assert payload["no_s5_wake"] is True
        assert payload["lease"]["lease_pid"] == "5151"
        assert payload["lease"]["lease_minutes"] == 180
        assert _events(conn, tid, "acer_fallback_local") == []
        assert _events(conn, tid, "ssh_fallback_local") == []


def _assert_pi_fallback(kanban_home, monkeypatch, handler, *, expected_state: str):
    _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    stub = _install_acer(monkeypatch, handler)

    def forbidden_ssh_gate(*_args, **_kwargs):
        raise AssertionError("Acer fallback must skip the SSH preflight")

    monkeypatch.setattr(kbd, "ssh_preflight_gate", forbidden_ssh_gate)
    spawned = _record_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        res = kbd.dispatch_once(conn)

        assert spawned == [(tid, str(kb.workspaces_root() / tid))]
        assert tid in [item[0] for item in res.spawned]
        events = _events(conn, tid, "acer_fallback_local")
        assert len(events) == 1
        payload = events[0]
        assert payload["state"] == expected_state
        assert payload["action"] == "pi"
        assert payload["backend"] == "local"
        assert payload["no_s5_wake"] is True
        assert payload["lease_age_seconds"] is None
        assert _events(conn, tid, "acer_preflight") == []
        assert _events(conn, tid, "spawn_failed") == []
        return stub, events[0]


def test_dispatch_leased_falls_back_to_pi(kanban_home, all_assignees_spawnable, monkeypatch):
    stub, payload = _assert_pi_fallback(
        kanban_home, monkeypatch, lambda args: (0, _LEASED_JSON, ""), expected_state=STATE_LEASED,
    )
    assert payload["lease_holder"] == "4321"
    assert payload["lease_active"] is True
    assert payload["lock_free"] is False
    assert "4321" in payload["fallback_reason"]
    assert stub.calls == [["status", "--json"]]


def test_dispatch_off_falls_back_to_pi_with_s5_wake_warning(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    stub, payload = _assert_pi_fallback(
        kanban_home, monkeypatch, lambda args: (69, "", _OFF_STDERR), expected_state=STATE_OFF,
    )
    assert "no S5 Wake-on-LAN/RTC wake" in payload["fallback_reason"]
    assert "press the power button" in payload["fallback_reason"]
    assert stub.calls == [["status", "--json"]]


def test_dispatch_unavailable_falls_back_to_pi(kanban_home, all_assignees_spawnable, monkeypatch):
    def handler(args):
        return 1, "", "acer-run: status failed: Connection refused\n"

    _, payload = _assert_pi_fallback(
        kanban_home, monkeypatch, handler, expected_state=STATE_UNAVAILABLE,
    )
    assert "Connection refused" in payload["fallback_reason"]


def test_dispatch_off_without_local_fallback_refuses_spawn(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    _write_profile(kanban_home, "acer-worker", _ssh_terminal(ssh_unreachable_fallback=""))
    _install_acer(monkeypatch, lambda args: (69, "", _OFF_STDERR))
    spawned = _record_spawn(monkeypatch)
    monkeypatch.setattr(
        kbd, "ssh_preflight_gate",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not run SSH preflight")),
    )
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        res = kbd.dispatch_once(conn)

        assert spawned == []
        assert res.spawned == []
        assert _events(conn, tid, "acer_fallback_local") == []
        failed = _events(conn, tid, "spawn_failed")
        assert len(failed) == 1
        assert "acer preflight:" in failed[0]["error"]
        assert "no S5 Wake-on-LAN/RTC wake" in failed[0]["error"]
        row = conn.execute(
            "SELECT status, consecutive_failures FROM tasks WHERE id = ?", (tid,),
        ).fetchone()
        assert row["status"] == "ready"
        assert row["consecutive_failures"] == 1


def test_dispatch_disarmed_acer_never_falls_back(kanban_home, all_assignees_spawnable, monkeypatch):
    _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    _install_acer(
        monkeypatch,
        lambda args: (2, json.dumps({"disarmed": "yes", "endpoint": "tunnel"}), "")
        if args[0] == "lease" else (0, _AVAILABLE_JSON, ""),
    )
    spawned = _record_spawn(monkeypatch)
    monkeypatch.setattr(
        kbd, "ssh_preflight_gate",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not run SSH preflight")),
    )
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        kbd.dispatch_once(conn)

        assert spawned == []
        assert _events(conn, tid, "acer_fallback_local") == []
        failed = _events(conn, tid, "spawn_failed")
        assert len(failed) == 1 and "disarmed" in failed[0]["error"]


def test_dispatch_real_disarmed_acer_refuses_instead_of_falling_back(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    _install_acer(
        monkeypatch,
        lambda args: (1, "", _REAL_DISARMED_STDERR)
        if args[0] == "lease" else (0, _AVAILABLE_JSON, ""),
    )
    spawned = _record_spawn(monkeypatch)
    monkeypatch.setattr(
        kbd, "ssh_preflight_gate",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not run SSH preflight")),
    )
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        kbd.dispatch_once(conn)

        assert spawned == []
        assert _events(conn, tid, "acer_fallback_local") == []
        failed = _events(conn, tid, "spawn_failed")
        assert len(failed) == 1
        assert failed[0]["error"] == (
            "acer preflight: Acer is disarmed (loaner mode); refusing Acer work"
        )


def test_dispatch_transport_lease_failure_still_falls_back(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    def handler(args):
        if args[0] == "lease":
            return 1, "", _REAL_TRANSPORT_STDERR
        return 0, _AVAILABLE_JSON, ""

    _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    _install_acer(monkeypatch, handler)
    monkeypatch.setattr(
        kbd, "ssh_preflight_gate",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not run SSH preflight")),
    )
    spawned = _record_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        kbd.dispatch_once(conn)

        assert spawned == [(tid, str(kb.workspaces_root() / tid))]
        assert _events(conn, tid, "spawn_failed") == []
        payload = _events(conn, tid, "acer_fallback_local")[0]
        assert payload["state"] == STATE_UNAVAILABLE
        assert "transport" in payload["fallback_reason"]
        assert payload["lease"]["acquired"] is False
        assert payload["lease"]["refused"] is False


def test_dispatch_lease_failure_falls_back_to_pi(kanban_home, all_assignees_spawnable, monkeypatch):
    def handler(args):
        if args[0] == "lease":
            return 1, "lease_failed=yes\n", ""
        return 0, _AVAILABLE_JSON, ""

    _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    _install_acer(monkeypatch, handler)
    monkeypatch.setattr(
        kbd, "ssh_preflight_gate",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not run SSH preflight")),
    )
    spawned = _record_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        kbd.dispatch_once(conn)

        assert spawned == [(tid, str(kb.workspaces_root() / tid))]
        payload = _events(conn, tid, "acer_fallback_local")[0]
        assert payload["state"] == STATE_UNAVAILABLE
        assert "lease failed" in payload["fallback_reason"]
        assert payload["lease"]["acquired"] is False


def test_dispatch_releases_lease_when_ssh_preflight_refuses(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    status_calls = {"n": 0}

    def handler(args):
        if args[0] == "lease" and "--release" in args:
            return 0, "released=5151\n", ""
        if args[0] == "lease":
            return 0, _LEASE_JSON, ""
        status_calls["n"] += 1
        if status_calls["n"] == 1:
            return 0, _AVAILABLE_JSON, ""
        return 0, json.dumps({"endpoint": "tunnel", "lease_active": "yes",
                              "lease_pids": "5151", "lock_free": "no"}), ""

    stub = _install_acer(monkeypatch, handler)
    spawned = _record_spawn(monkeypatch)
    monkeypatch.setattr(kbd, "ssh_preflight_gate", lambda *_a, **_k: None)
    with kbc.connect_closing() as conn:
        _task_for_assignee(conn, "acer-worker")
        kbd.dispatch_once(conn)

        assert spawned == []
        assert ["lease", "--release"] in stub.calls


def test_dispatch_releases_lease_when_ssh_preflight_falls_back(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    status_calls = {"n": 0}

    def handler(args):
        if args[0] == "lease" and "--release" in args:
            return 0, "released=5151\n", ""
        if args[0] == "lease":
            return 0, _LEASE_JSON, ""
        status_calls["n"] += 1
        if status_calls["n"] == 1:
            return 0, _AVAILABLE_JSON, ""
        return 0, json.dumps({"endpoint": "tunnel", "lease_active": "yes",
                              "lease_pids": "5151", "lock_free": "no"}), ""

    stub = _install_acer(monkeypatch, handler)
    spawned = _record_spawn(monkeypatch)
    monkeypatch.setattr(kbd, "ssh_preflight_gate", lambda *_a, **_k: ssh_preflight.SSH_FALLBACK_LOCAL)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        kbd.dispatch_once(conn)

        assert spawned == [(tid, str(kb.workspaces_root() / tid))]
        assert ["lease", "--release"] in stub.calls


def test_dispatch_releases_lease_when_spawn_raises(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    status_calls = {"n": 0}

    def handler(args):
        if args[0] == "lease" and "--release" in args:
            return 0, "released=5151\n", ""
        if args[0] == "lease":
            return 0, _LEASE_JSON, ""
        status_calls["n"] += 1
        if status_calls["n"] == 1:
            return 0, _AVAILABLE_JSON, ""
        return 0, json.dumps({"endpoint": "tunnel", "lease_active": "yes",
                              "lease_pids": "5151", "lock_free": "no"}), ""

    stub = _install_acer(monkeypatch, handler)

    def boom(*_args, **_kwargs):
        raise RuntimeError("spawn refused")

    monkeypatch.setattr(kbd, "_default_spawn", boom)
    monkeypatch.setattr(kbd, "ssh_preflight_gate", lambda *_a, **_k: True)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        res = kbd.dispatch_once(conn)

        assert res.spawned == []
        assert ["lease", "--release"] in stub.calls
        failed = _events(conn, tid, "spawn_failed")
        assert len(failed) == 1 and "spawn refused" in failed[0]["error"]


def test_dispatch_non_acer_ssh_profile_skips_acer_gate(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    _write_profile(
        kanban_home, "other-worker", _ssh_terminal(ssh_host="pi.example.com", ssh_port="22"),
    )

    def forbidden(args):
        raise AssertionError(f"Acer gate must not run for a non-Acer ssh profile: {args}")

    _install_acer(monkeypatch, forbidden)
    ssh_calls: list[int] = []
    monkeypatch.setattr(kbd, "ssh_preflight_gate", lambda *_a, **_k: ssh_calls.append(1) or True)
    spawned = _record_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "other-worker")
        kbd.dispatch_once(conn)

        assert spawned == [(tid, str(kb.workspaces_root() / tid))]
        assert ssh_calls == [1]
        assert _events(conn, tid, "acer_fallback_local") == []
        assert _events(conn, tid, "acer_preflight") == []


def test_dispatch_acer_run_missing_defers_to_ssh_preflight(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    monkeypatch.setattr(acer, "find_acer_run", lambda: None)
    ssh_calls: list[int] = []
    monkeypatch.setattr(kbd, "ssh_preflight_gate", lambda *_a, **_k: ssh_calls.append(1) or True)
    spawned = _record_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        kbd.dispatch_once(conn)

        assert spawned == [(tid, str(kb.workspaces_root() / tid))]
        assert ssh_calls == [1]
        assert _events(conn, tid, "acer_fallback_local") == []
        assert _events(conn, tid, "acer_preflight") == []


def test_acer_fallback_event_reaches_worker_policy(kanban_home, all_assignees_spawnable, monkeypatch):
    """The Acer fallback rides the same run-scoped seam as ``ssh_fallback_local``."""
    from gateway import session_kanban
    from gateway.session_contract import SessionActor

    profile = _write_profile(kanban_home, "acer-worker", _ssh_terminal())
    _install_acer(monkeypatch, lambda args: (0, _LEASED_JSON, ""))
    monkeypatch.setattr(kbd, "ssh_preflight_gate", lambda *_a, **_k: True)
    _record_spawn(monkeypatch)
    board = kb.get_current_board()
    with kbc.connect_closing() as conn:
        tid = _task_for_assignee(conn, "acer-worker")
        kbd.dispatch_once(conn, board=board)
        task = kb.get_task(conn, tid)
    actor = SessionActor("owner", str(profile), frozenset({"session:create"}), "transport")
    connection = SimpleNamespace(
        authority=SimpleNamespace(profile_id=str(profile)), actor=actor, native_owner=True,
    )
    params = dict(board=board, task_id=tid, run_id=task.current_run_id, claim_lock=task.claim_lock)
    config = {"model": {"default": "loop-model", "provider": "custom"},
              "platform_toolsets": {"cli": ["terminal"]}}
    policy, _ = session_kanban.build_kanban_policy(connection, params, config)
    assert json.loads(policy.kanban_json)["fallback_backend"] == "local"
