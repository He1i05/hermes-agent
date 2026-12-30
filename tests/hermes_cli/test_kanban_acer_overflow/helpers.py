"""Stage 3 dynamic Acer overflow (spec §12.10 rows 1–12).

Hermetic: temp HERMES_HOME / kanban home, temp ssh key (0600), fake ``subprocess.run`` for
the probe and per-card preflight; no real ssh, no Acer, no production state.
"""

from __future__ import annotations

import fcntl
import io
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_acer_overflow as acer
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_ssh_artifacts as artifacts
from hermes_cli import kanban_ssh_preflight as preflight

_REMOTE_ROOT = "/srv/hermes-work/kanban"
_OK_SAMPLE = {"mem_total_kib": 8 * 1024 * 1024, "mem_available_kib": 4 * 1024 * 1024}
_PROBE_OK = (
    "ACER_SSH_OK mem_avail_mb=4096 load1=0.50 nproc=4 lock_free=1 slice_present=1 bus_present=1\n"
)
_LAN_HOST = "192.168.8.231"
_LEASE_PID = "LEASE_PID=4242\n"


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
    """Stage 4 defaults (design §5) with the Acer-side gates on."""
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
        "pi_first": True,
        "endpoint_order": ["lan", "tunnel"],
        "lan_host": _LAN_HOST,
        "lan_port": 22,
        "lan_connect_timeout_seconds": 2.0,
        "tunnel_connect_timeout_seconds": 4.0,
        "acer_min_mem_available_mb": 1536,
        "acer_max_load_per_core": 1.0,
        "admission_lock": True,
        "acer_ssh_slice": False,
        "acer_memory_mb": 3072,
        "acer_cpu_quota": 150,
        "acer_tasks_max": 256,
        "lease_ttl_seconds": 14400,
        "lease_file": "~/.hermes/state/acer-overflow/leases.json",
    }
    block.update(overrides)
    return block


def _stage3_block(**overrides):
    """Stage 3 semantics pinned explicitly: eager routing, tunnel-only, no lease, no gates."""
    block = _overflow_block(
        pi_first=False, endpoint_order=["tunnel"], admission_lock=False,
        acer_min_mem_available_mb=0, acer_max_load_per_core=0.0,
    )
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


def _ok_memory(monkeypatch, sample: dict | None = None) -> None:
    value = dict(_OK_SAMPLE if sample is None else sample)
    monkeypatch.setattr(kbd, "_system_memory_sample", lambda: value)


def _state_path(home: Path) -> Path:
    return home / "state" / "acer-overflow" / "availability.json"


def _write_availability(home: Path, **fields) -> Path:
    path = _state_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fields) + "\n", encoding="utf-8")
    path.chmod(0o600)
    return path


def _seed_availability(
    home: Path, *, available=True, ttl=3600, disarmed=False, reason="", failures=0,
    endpoint="tunnel", host="127.0.0.1", port=22222, mem_avail_mb=4096, load1=0.5, nproc=4,
    lock_free=True, slice_present=True, bus_present=True,
):
    now = int(time.time())
    return _write_availability(
        home, available=available, checked_at=now, expires_at=now + ttl, endpoint=endpoint,
        host=host, port=port, reason=reason, disarmed=disarmed, failures=failures,
        mem_avail_mb=mem_avail_mb, load1=load1, nproc=nproc, admission_lock_free=lock_free,
        slice_present=slice_present, bus_present=bus_present, schema=2,
    )


def _seed_lan(overflow_home: Path, **overrides):
    """Cache a fresh, healthy LAN-endpoint availability row."""
    return _seed_availability(
        overflow_home, endpoint="lan", host=_LAN_HOST, port=22, **overrides,
    )


def _fake_ssh(
    *, probe=(0, _PROBE_OK, ""), preflight_result=(0, "ACER_SSH_OK\n", ""),
    lease_result=(0, _LEASE_PID, ""), calls=None, by_host=None, probe_seq=None,
):
    """Fake ``subprocess.run`` for probe / preflight / lease ssh invocations."""

    def _run(argv, **_kwargs):
        if calls is not None:
            calls.append(list(argv))
        command = argv[-1] if argv else ""
        if "mkdir -p" in command:
            rc, out, err = preflight_result
            if by_host is not None:
                target = argv[argv.index("--") + 1] if "--" in argv else ""
                override = by_host.get(target.split("@")[-1].split(":")[0])
                if override is not None:
                    rc, out, err = override
        elif "LEASE_PID" in command:
            rc, out, err = lease_result
        elif "pkill" in command:
            rc, out, err = (0, "LEASE_RELEASED\n", "")
        elif probe_seq:
            rc, out, err = probe_seq.pop(0)
        else:
            rc, out, err = probe
        return subprocess.CompletedProcess(argv, rc, out, err)

    return _run


def _lease_block(**overrides):
    """Fake ssh whose admission-lease acquire answers ``LEASE_BUSY`` (rc 75)."""
    return _fake_ssh(lease_result=(75, "LEASE_BUSY\n", ""), **overrides)


def _forbid_ssh(monkeypatch):
    def _forbidden(argv, **_kwargs):
        raise AssertionError(f"unexpected ssh invocation: {argv!r}")

    monkeypatch.setattr(acer.subprocess, "run", _forbidden)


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


def _event_run_ids(conn, task_id: str, kind: str) -> list:
    return [
        row[0]
        for row in conn.execute(
            "SELECT run_id FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
            (task_id, kind),
        ).fetchall()
    ]


def _marker_body(extra: str = "") -> str:
    return f"work the task\nACER-ELIGIBLE: yes\n{extra}"


def _make_ready(conn, title: str, assignee: str = "builder", body: str | None = None, priority: int = 0) -> str:
    return kb.create_task(
        conn, title=title, body=body, assignee=assignee, workspace_kind="scratch", priority=priority,
    )


def _running_task(conn, assignee: str) -> str:
    tid = kb.create_task(conn, title=f"busy-{assignee}", assignee=assignee, workspace_kind="scratch")
    claimed = kb.claim_task(conn, tid)
    assert claimed is not None
    return tid


def _routed_running_task(conn) -> str:
    tid = _running_task(conn, "builder")
    task = kb.get_task(conn, tid)
    acer.record_overflow_spawn(
        conn, tid, run_id=task.current_run_id, remote_workspace=f"{_REMOTE_ROOT}/{tid}",
        host="127.0.0.1", port=22222, user="hermes-runner", ssh_profile="acer-worker",
        endpoint="tunnel",
    )
    return tid


def _count_running(conn) -> int:
    return int(conn.execute("SELECT COUNT(*) FROM tasks WHERE status = 'running'").fetchone()[0])


def _set_workspace(conn, tid: str, workspace: Path) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET workspace_path = ? WHERE id = ?", (str(workspace), tid))


def _claim_ready(conn, tid: str):
    claimed = kb.claim_task(conn, tid)
    assert claimed is not None
    return kb.get_task(conn, tid)


def _policy_for(conn, tid: str, profile_home: str):
    from gateway import session_kanban
    from gateway.session_contract import SessionActor

    task = kb.get_task(conn, tid)
    actor = SessionActor("owner", profile_home, frozenset({"session:create"}), "transport")
    connection = SimpleNamespace(
        authority=SimpleNamespace(profile_id=profile_home), actor=actor, native_owner=True,
    )
    params = dict(board=kb.get_current_board(), task_id=tid, run_id=task.current_run_id,
                  claim_lock=task.claim_lock)
    config = {"model": {"default": "loop-model", "provider": "custom"},
              "platform_toolsets": {"cli": ["terminal"]}}
    policy, _ = session_kanban.build_kanban_policy(connection, params, config)
    return policy


def _seed_prior_spawn(conn, tid: str) -> None:
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "acer_overflow_spawn", {
            "remote_workspace": f"{_REMOTE_ROOT}/{tid}", "host": "127.0.0.1",
            "port": 22222, "user": "hermes-runner", "ssh_profile": "acer-worker",
            "endpoint": "tunnel",
        }, run_id=None)
