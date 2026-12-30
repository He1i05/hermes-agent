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


# ---------------------------------------------------------------------------
# Row 1: default-disabled no-op
# ---------------------------------------------------------------------------


def test_defaults_disabled_noop(overflow_home, tmp_path, all_assignees_spawnable, monkeypatch):
    from hermes_cli.profiles import resolve_profile_env

    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block(enabled=False)))
    _ok_memory(monkeypatch)
    _forbid_ssh(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)

    caps_disabled = kbd.resolve_dispatch_caps()
    _set_config(monkeypatch, _kanban())
    assert caps_disabled == kbd.resolve_dispatch_caps() == {
        "max_spawn": None, "max_in_progress": 4, "max_in_progress_per_profile": 2,
        "default_assignee": None,
        # Reversible per-profile cap overrides (dispatcher hygiene): {} by default, so the
        # effective caps are unchanged whether overflow is enabled or disabled.
        "max_in_progress_per_profile_overrides": {},
    }
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block(enabled=False)))

    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "alice")
        tid = _make_ready(conn, "eligible-but-disabled", body=_marker_body(), priority=9)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == []
        assert res.spawned == [] and res.acer_overflow_routed == [] and res.acer_overflow_deferred == []
        assert _events(conn, tid, "acer_overflow_spawn") == []
        assert _events(conn, tid, "acer_overflow_deferred") == []
        assert _count_running(conn) == 4
        assert kb.get_task(conn, tid).status == "ready"
    assert not _state_path(overflow_home).exists()
    assert not _state_path(overflow_home).parent.exists()
    assert resolve_profile_env("acer-worker")  # acer-worker exists but was never probed/used


def test_defaults_absent_spawns_local_without_events(overflow_home, tmp_path, all_assignees_spawnable,
                                                     monkeypatch):
    _acer_profile(overflow_home, tmp_path)
    builder_home = _subject_profile(overflow_home, "builder")
    _set_config(monkeypatch, _kanban())
    _ok_memory(monkeypatch)
    _forbid_ssh(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "eligible-default-off", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert [item[0] for item in res.spawned] == [tid]
        assert res.acer_overflow_routed == [] and res.acer_overflow_deferred == []
        assert _events(conn, tid, "acer_overflow_spawn") == []
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "running"
        # Worker policy stays the assignee's (no override without an event).
        policy = _policy_for(conn, tid, str(builder_home))
        terminal = json.loads(policy.terminal_json)
        assert terminal.get("TERMINAL_ENV", "local") == "local"
        assert not terminal.get("TERMINAL_SSH_HOST")
        assert not terminal.get("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT")
        assert "acer_overflow" not in json.loads(policy.kanban_json)
    assert not _state_path(overflow_home).exists()


# ---------------------------------------------------------------------------
# Row 2: eligibility matrix
# ---------------------------------------------------------------------------


def test_eligibility_role_workspace_marker_denylist(overflow_home):
    cfg = acer.load_acer_overflow_config({"acer_overflow": _stage3_block()})
    ws = str(kb.workspaces_root() / "t_x")
    base = {
        "id": "t_x", "assignee": "builder", "workspace_kind": "scratch",
        "workspace_path": None, "body": _marker_body(),
    }
    assert acer.acer_overflow_eligible(base, cfg=cfg)
    assert acer.acer_overflow_eligible({**base, "assignee": "scout"}, cfg=cfg)
    assert acer.acer_overflow_eligible({**base, "body": "  ACER-ELIGIBLE: yes  \n"}, cfg=cfg)

    for bad_assignee in ("wiki-keeper", "default", "researcher", "acer-worker", "Builder"):
        assert not acer.acer_overflow_eligible({**base, "assignee": bad_assignee}, cfg=cfg), bad_assignee
    # roles config can never add wiki-keeper or any non-allowlisted assignee
    clamped = acer.load_acer_overflow_config(
        {"acer_overflow": _stage3_block(roles=["wiki-keeper", "builder", "other"])}
    )
    assert clamped.roles == ("builder",)
    assert not acer.acer_overflow_eligible({**base, "assignee": "wiki-keeper"}, cfg=clamped)

    for kind in ("dir", "worktree", None, "", "scratch2"):
        assert not acer.acer_overflow_eligible({**base, "workspace_kind": kind}, cfg=cfg), kind

    for body in (
        "no marker here", "acer-eligible: yes", "ACER-ELIGIBLE: YES",
        "prefix ACER-ELIGIBLE: yes", "ACER-ELIGIBLE: yes please",
    ):
        assert not acer.acer_overflow_eligible({**base, "body": body}, cfg=cfg), body

    assert not acer.acer_overflow_eligible(
        {**base, "body": "ACER-ELIGIBLE: yes\nACER-LOCAL: yes\n"}, cfg=cfg,
    )
    for token in acer._DENY_TOKENS:
        body = f"work\nACER-ELIGIBLE: yes\nsee {token} for details\n"
        assert not acer.acer_overflow_eligible({**base, "body": body}, cfg=cfg), token

    for foreign in (
        "~/notes.txt", "/home/juozas/notes.txt", "~/.hermes/state/x",
        "/home/juozas/.hermes/kanban/workspaces/other_task", "/home/juozas/other_dir/",
    ):
        body = f"ACER-ELIGIBLE: yes\nuse {foreign}\n"
        assert not acer.acer_overflow_eligible({**base, "body": body}, cfg=cfg), foreign

    # The task's own workspace path (and descendants) is allowed.
    assert acer.acer_overflow_eligible(
        {**base, "body": f"ACER-ELIGIBLE: yes\nwork in {ws}\n"}, cfg=cfg,
    )
    assert acer.acer_overflow_eligible(
        {**base, "body": f"ACER-ELIGIBLE: yes\nwrite {ws}/out.txt\n"}, cfg=cfg,
    )
    explicit = "/home/juozas/.hermes/kanban/workspaces/custom-dir"
    assert acer.acer_overflow_eligible(
        {**base, "workspace_path": explicit,
         "body": f"ACER-ELIGIBLE: yes\nwork in {explicit}\n"}, cfg=cfg,
    )


def test_eligibility_reviewer_in_allowlist_and_default_roles(overflow_home):
    """D4: reviewer joins builder/scout for scratch-card overflow; all other roles stay out."""
    assert acer._ALLOWED_ROLES == frozenset({"builder", "scout", "reviewer"})
    assert tuple(acer._DEFAULT_ROLES) == ("builder", "scout", "reviewer")
    default_cfg = acer.load_acer_overflow_config({"acer_overflow": {}})
    assert default_cfg.roles == ("builder", "scout", "reviewer")
    cfg = acer.load_acer_overflow_config(
        {"acer_overflow": {"roles": ["builder", "scout", "reviewer", "wiki-keeper"]}}
    )
    assert cfg.roles == ("builder", "scout", "reviewer")
    base = {"id": "t_x", "assignee": "reviewer", "workspace_kind": "scratch",
            "workspace_path": None, "body": _marker_body()}
    assert acer.acer_overflow_eligible(base, cfg=cfg)
    for denied in ("wiki-keeper", "default", "acer-worker", "Builder"):
        assert not acer.acer_overflow_eligible({**base, "assignee": denied}, cfg=cfg), denied
    # Scratch-only, opt-in marker and deny tokens are unchanged for reviewer cards too.
    assert not acer.acer_overflow_eligible({**base, "workspace_kind": "worktree"}, cfg=cfg)
    assert not acer.acer_overflow_eligible({**base, "body": "no marker"}, cfg=cfg)
    assert not acer.acer_overflow_eligible({**base, "body": "ACER-ELIGIBLE: yes\nsystemctl\n"}, cfg=cfg)


def test_eligibility_remote_opt_in_opens_repo_refs_only(overflow_home):
    """``ACER-ELIGIBLE: remote`` is the explicit opt-in for a scratch card citing repo/wiki paths."""
    cfg = acer.load_acer_overflow_config({"acer_overflow": _stage3_block()})
    base = {"id": "t_x", "assignee": "builder", "workspace_kind": "scratch",
            "workspace_path": None}
    repo_ref = "read /home/juozas/.hermes/hermes-agent/hermes_cli/kanban_dispatch_health.py\n"
    # Plain ``yes`` still refuses repo/wiki references: the audit's 0/178 routing gate.
    plain = acer.acer_overflow_eligibility(
        {**base, "body": "ACER-ELIGIBLE: yes\nsee ~/.hermes/hermes-agent/x\n"}, cfg=cfg,
    )
    assert not plain.eligible and plain.reason == "deny-token:~/.hermes/hermes-agent"
    plain_abs = acer.acer_overflow_eligibility(
        {**base, "body": "ACER-ELIGIBLE: yes\n" + repo_ref}, cfg=cfg,
    )
    assert not plain_abs.eligible and plain_abs.reason.startswith("foreign-home-path:")
    # Explicit remote opt-in allows read-only repo/wiki roots, tilde or absolute form.
    remote = acer.acer_overflow_eligibility(
        {**base, "body": "ACER-ELIGIBLE: remote\nread ~/.hermes/hermes-agent/x and "
                         "/home/juozas/knowledge/wiki/y\n"},
        cfg=cfg,
    )
    assert remote.eligible and remote.opt_in == "remote"
    # It never relaxes a hard-deny host/control-plane/secret token.
    for token in acer._HARD_DENY_TOKENS:
        verdict = acer.acer_overflow_eligibility(
            {**base, "body": f"ACER-ELIGIBLE: remote\nsee {token}\n"}, cfg=cfg,
        )
        assert not verdict.eligible and verdict.reason == f"deny-token:{token}", token
    # The operator-only local marker still wins, and foreign home paths stay refused.
    local = acer.acer_overflow_eligibility(
        {**base, "body": "ACER-ELIGIBLE: remote\nACER-LOCAL: yes\n" + repo_ref}, cfg=cfg,
    )
    assert not local.eligible and local.reason == "local-marker"
    foreign = acer.acer_overflow_eligibility(
        {**base, "body": "ACER-ELIGIBLE: remote\nuse /home/juozas/notes.txt\n"}, cfg=cfg,
    )
    assert not foreign.eligible and foreign.reason.startswith("foreign-home-path:")
    # An unrecognized marker is not an opt-in and the refusal names it.
    typo = acer.acer_overflow_eligibility({**base, "body": "ACER-ELIGIBLE: maybe\n"}, cfg=cfg)
    assert not typo.eligible and typo.reason == "marker-unrecognized:maybe"


def test_eligibility_worktree_marker_requires_remote_mappable_workspace(overflow_home, tmp_path):
    """``ACER-ELIGIBLE: worktree`` only admits a worktree whose workspace maps onto the remote root."""
    cfg = acer.load_acer_overflow_config({"acer_overflow": _stage3_block()})
    _acer_profile(overflow_home, tmp_path)
    body = ("ACER-ELIGIBLE: worktree\nedit "
            "/home/juozas/.hermes/hermes-agent/hermes_cli/foo.py\n")
    mapped_ws = str(kb.workspaces_root() / "t_x")
    repo_ws = "/home/juozas/.hermes/hermes-agent/.worktrees/t_x"
    refused = acer.acer_overflow_eligibility(
        {"id": "t_x", "assignee": "builder", "workspace_kind": "worktree",
         "workspace_path": repo_ws, "body": body}, cfg=cfg,
    )
    assert not refused.eligible and refused.reason == "worktree-not-remotely-mappable"
    mapped = acer.acer_overflow_eligibility(
        {"id": "t_x", "assignee": "builder", "workspace_kind": "worktree",
         "workspace_path": mapped_ws, "body": body}, cfg=cfg,
    )
    assert mapped.eligible and mapped.opt_in == "worktree"
    # A worktree card never rides on the plain or remote marker.
    for marker in ("yes", "remote"):
        verdict = acer.acer_overflow_eligibility(
            {"id": "t_x", "assignee": "builder", "workspace_kind": "worktree",
             "workspace_path": mapped_ws, "body": f"ACER-ELIGIBLE: {marker}\n"}, cfg=cfg,
        )
        assert not verdict.eligible and verdict.reason == "workspace-not-scratch"


# ---------------------------------------------------------------------------
# Row 3: availability cache TTL / backoff / disarm / single-flight
# ---------------------------------------------------------------------------


def test_availability_cache_ttl_backoff_disarm(overflow_home, tmp_path, monkeypatch):
    cfg = acer.load_acer_overflow_config({"acer_overflow": _stage3_block()})
    key = _acer_profile(overflow_home, tmp_path)
    calls: list[list[str]] = []
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))

    state = acer.refresh_availability(cfg, now=1000)
    assert state.available is True and state.disarmed is False
    assert state.expires_at == 1000 + 60 and state.endpoint == "tunnel"
    assert (state.host, state.port) == ("127.0.0.1", 22222)
    assert (state.mem_avail_mb, state.load1, state.nproc) == (4096, 0.5, 4)
    assert state.admission_lock_free is True and state.slice_present is True and state.bus_present is True
    assert state.schema == 2
    assert len(calls) == 1
    argv = calls[0]
    assert argv[0] == "ssh" and "BatchMode=yes" in argv and "ConnectTimeout=4" in argv
    assert argv[argv.index("-i") + 1] == str(key)
    assert argv[argv.index("-p") + 1] == "22222"
    assert argv[-2] == "hermes-runner@127.0.0.1"
    assert "ACER_SSH_OK" in argv[-1] and "MemAvailable" in argv[-1]
    state_path = _state_path(overflow_home)
    assert (state_path.stat().st_mode & 0o777) == 0o600
    assert (state_path.parent.stat().st_mode & 0o777) == 0o700
    raw_cache = json.loads(state_path.read_text(encoding="utf-8"))
    assert raw_cache["schema"] == 2 and raw_cache["host"] == "127.0.0.1" and raw_cache["port"] == 22222

    # unexpired cache: no ssh on the hot path
    fresh = acer.refresh_availability(cfg, now=1030)
    assert fresh.available is True and fresh.expires_at == 1060
    assert len(calls) == 1

    # expired -> one probe
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))
    renewed = acer.refresh_availability(cfg, now=1061)
    assert renewed.available is True and renewed.expires_at == 1061 + 60
    assert len(calls) == 2

    # unreachable -> doubling backoff 60 -> 120 -> 240 -> 480 -> 600 (clamped)
    fail = _fake_ssh(
        probe=(255, "", "ssh: connect to host 127.0.0.1 port 22222: Connection refused"), calls=calls,
    )
    monkeypatch.setattr(acer.subprocess, "run", fail)
    expected = [(1121, 60, 1), (1181, 120, 2), (1301, 240, 3), (1541, 480, 4), (2021, 600, 5)]
    for now, ttl, failures in expected:
        state = acer.refresh_availability(cfg, now=now)
        assert state.available is False and state.disarmed is False
        assert state.failures == failures and state.expires_at == now + ttl
        assert state.reason == "tunnel:unreachable"

    # rc 69 / stderr disarmed -> unavailable + disarmed, max backoff
    monkeypatch.setattr(
        acer.subprocess, "run",
        _fake_ssh(probe=(69, "", "bridge is disarmed for loaner")),
    )
    disarmed = acer.refresh_availability(cfg, now=2700)
    assert disarmed.available is False and disarmed.disarmed is True
    assert disarmed.reason == "disarmed" and disarmed.expires_at == 2700 + 600
    status, reason = preflight.classify_ssh_failure(69, "", "bridge is disarmed for loaner")
    assert (status, reason) == ("refused", "disarmed")

    # local loaner-state disarmed short-circuits WITHOUT ssh
    loaner = overflow_home / "state" / "acer-run" / "loaner-state.json"
    loaner.parent.mkdir(parents=True, exist_ok=True)
    loaner.write_text(json.dumps({"disarmed": True}) + "\n", encoding="utf-8")
    _forbid_ssh(monkeypatch)
    short = acer.refresh_availability(cfg, now=4000)
    assert short.available is False and short.disarmed is True
    assert short.reason == "loaner-disarmed-state"
    loaner.unlink()

    # single-flight: a held lock means the tick uses the existing cache and never probes
    _write_availability(
        overflow_home, available=True, checked_at=10, expires_at=20, endpoint="tunnel",
        reason="", disarmed=False, failures=0,
    )
    calls.clear()
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))
    lock_file = _state_path(overflow_home).with_name("availability.lock")
    fd = os.open(str(lock_file), os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        held = acer.refresh_availability(cfg, now=30)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    assert calls == []
    assert held.expires_at == 20  # existing (expired) cache verbatim -> consumer treats as unavailable
    assert acer.read_availability(cfg) is not None


# ---------------------------------------------------------------------------
# Row 4: budget — global overflow, per-profile headroom, routed cap, ineligible
# ---------------------------------------------------------------------------


def test_plan_budget_global_overflow_and_ineligible_never_consumes(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    calls: list[list[str]] = []
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "alice")
        ineligible = _make_ready(conn, "unmarked", body="just a local card\n", priority=10)
        eligible = _make_ready(conn, "marked", body=_marker_body(), priority=5)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(eligible, str(kb.workspaces_root() / eligible))]
        assert res.acer_overflow_routed == [eligible]
        assert res.acer_overflow_deferred == []
        spawn_events = _events(conn, eligible, "acer_overflow_spawn")
        assert spawn_events == [{
            "remote_workspace": f"{_REMOTE_ROOT}/{eligible}",
            "host": "127.0.0.1",
            "port": 22222,
            "user": "hermes-runner",
            "ssh_profile": "acer-worker",
            "endpoint": "tunnel",
        }]
        assert _event_run_ids(conn, eligible, "acer_overflow_spawn") == [
            kb.get_task(conn, eligible).current_run_id
        ]
        assert _events(conn, ineligible, "acer_overflow_spawn") == []
        assert _events(conn, ineligible, "acer_overflow_deferred") == []
        assert kb.get_task(conn, ineligible).status == "ready"
        assert kb.get_task(conn, eligible).status == "running"
        assert _count_running(conn) == 5  # base 4 + overflow 1
        preflight_cmd = f"printf ACER_SSH_OK && mkdir -p -- {_REMOTE_ROOT}/{eligible}"
        assert any(argv[-1] == preflight_cmd for argv in calls)


def test_plan_budget_per_profile_headroom_for_eligible_only(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh())
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(2):
            _running_task(conn, "builder")
        eligible = _make_ready(conn, "eligible-builder", body=_marker_body(), priority=10)
        ineligible = _make_ready(conn, "unmarked-builder", body="plain builder work\n", priority=5)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(eligible, str(kb.workspaces_root() / eligible))]
        assert res.acer_overflow_routed == [eligible]
        capped = [entry[0] for entry in res.skipped_per_profile_capped]
        assert ineligible in capped
        assert kb.get_task(conn, ineligible).status == "ready"
        assert _events(conn, ineligible, "acer_overflow_spawn") == []


def test_plan_eligible_routed_does_not_consume_base_slot(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh())
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(3):
            _running_task(conn, "alice")
        first = _make_ready(conn, "first", body=_marker_body(), priority=10)
        second = _make_ready(conn, "second", body=_marker_body(), priority=5)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        # base 4, running 3 -> base room 1 + routed room 1: first routes, second takes the base slot.
        assert sorted(item[0] for item in spawns) == sorted([first, second])
        assert res.acer_overflow_routed == [first]
        assert _events(conn, first, "acer_overflow_spawn") and not _events(conn, second, "acer_overflow_spawn")
        assert _count_running(conn) == 5


def test_plan_budget_routed_cap_1_enforced(overflow_home, tmp_path, all_assignees_spawnable, monkeypatch):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh())
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        # One routed card already running (cap 1) + base room -> next eligible uses ONLY a base slot.
        _routed_running_task(conn)
        eligible = _make_ready(conn, "next-eligible", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(eligible, str(kb.workspaces_root() / eligible))]
        assert res.acer_overflow_routed == []
        assert _events(conn, eligible, "acer_overflow_spawn") == []
        assert _events(conn, eligible, "acer_overflow_deferred") == []


def test_plan_budget_routed_cap_full_with_base_full_grants_nothing(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh())
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "alice")
        _routed_running_task(conn)  # total running = base(4) + 1 routed (routed cap 1)
        eligible = _make_ready(conn, "blocked-by-routed-cap", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == []
        assert res.spawned == []
        assert kb.get_task(conn, eligible).status == "ready"
        assert _events(conn, eligible, "acer_overflow_spawn") == []


def test_plan_budget_unavailable_returns_to_base(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=False, reason="unreachable")
    _forbid_ssh(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "alice")
        eligible = _make_ready(conn, "no-overflow-when-offline", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [] and res.acer_overflow_routed == []
        assert res.acer_overflow_deferred == []  # first attempt, not pinned: just waits for a base slot
        assert kb.get_task(conn, eligible).status == "ready"
        assert _events(conn, eligible, "acer_overflow_spawn") == []


# ---------------------------------------------------------------------------
# Row 5: memory guard + explicit base requirement
# ---------------------------------------------------------------------------


def test_plan_memory_guard_and_explicit_base(overflow_home, tmp_path, all_assignees_spawnable,
                                             monkeypatch):
    _acer_profile(overflow_home, tmp_path)
    cfg = acer.load_acer_overflow_config({"acer_overflow": _stage3_block()})
    # Guard checks are unit-level first: no probe state is created when the guard fails.
    for sample, reason in (
        ({"mem_total_kib": 4 * 1024 * 1024, "mem_available_kib": 700 * 1024}, "memory-low"),
        ({"mem_total_kib": 1 * 1024 * 1024, "mem_available_kib": 100 * 1024}, "memory-pressure:elevated"),
        ({"mem_total_kib": 1 * 1024 * 1024, "mem_available_kib": 32 * 1024}, "memory-pressure:critical"),
        ({}, "memory-unknown"),
    ):
        pressure = kbd._memory_pressure_level(sample)
        plan = acer.plan_acer_overflow(
            None, cfg=cfg, base_global=4, explicit_base=True, running_total=0,
            pressure=pressure, sample=sample, now=1000,
        )
        assert plan.enabled is False and plan.available is False and plan.overflow_room == 0
        assert plan.reason == reason, (sample, plan.reason)
        assert not _state_path(overflow_home).exists()
    plan = acer.plan_acer_overflow(
        None, cfg=cfg, base_global=4, explicit_base=False, running_total=0,
        pressure="ok", sample=_OK_SAMPLE, now=1000,
    )
    assert plan.enabled is False and plan.reason == "base-not-explicit"
    assert not _state_path(overflow_home).exists()

    # Dispatch-level: a memory-derived max_in_progress never enables overflow.
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block(), max_in_progress=None))
    monkeypatch.setattr(kbd, "derive_default_max_in_progress", lambda sample=None: 4)
    _ok_memory(monkeypatch)
    _forbid_ssh(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)
    caps = kbd.resolve_dispatch_caps()
    assert caps["max_in_progress"] == 4
    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "alice")
        eligible = _make_ready(conn, "derived-cap-no-overflow", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **caps)
        assert spawns == [] and res.acer_overflow_routed == []
        assert kb.get_task(conn, eligible).status == "ready"
    assert not _state_path(overflow_home).exists()

    # Dispatch-level: explicit base but low MemAvailable -> overflow 0 even with available cache.
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch, {"mem_total_kib": 4 * 1024 * 1024, "mem_available_kib": 700 * 1024})
    _seed_availability(overflow_home, available=True)
    _forbid_ssh(monkeypatch)
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh())
    spawns = _fake_default_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "bob")
        eligible = _make_ready(conn, "low-memory", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [] and res.acer_overflow_routed == []
        assert kb.get_task(conn, eligible).status == "ready"


# ---------------------------------------------------------------------------
# Row 6: policy override terminal_json (with/without event, invalid scope refusal)
# ---------------------------------------------------------------------------


def test_policy_override_terminal_json(overflow_home, tmp_path, monkeypatch):
    from persistence.core.errors import AuthorityRefusal

    key = _acer_profile(overflow_home, tmp_path)
    builder_home = str(_subject_profile(overflow_home, "builder"))
    _set_config(monkeypatch, _kanban())
    _ok_memory(monkeypatch)
    _forbid_ssh(monkeypatch)

    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "override", assignee="builder", body=_marker_body())
        workspace = kb.workspaces_root() / tid
        _set_workspace(conn, tid, workspace)
        task = _claim_ready(conn, tid)
        acer.record_overflow_spawn(
            conn, tid, run_id=task.current_run_id, remote_workspace=f"{_REMOTE_ROOT}/{tid}",
            host="127.0.0.1", port=22222, user="hermes-runner", ssh_profile="acer-worker",
            endpoint="tunnel",
        )

        policy = _policy_for(conn, tid, builder_home)
        terminal = json.loads(policy.terminal_json)
        expected = dict(acer.validate_acer_worker_scope("acer-worker").scope)
        expected["TERMINAL_CWD"] = str(workspace)
        assert terminal == expected  # replaced wholesale from the acer-worker scope
        assert terminal["TERMINAL_ENV"] == "ssh"
        assert terminal["TERMINAL_SSH_HOST"] == "127.0.0.1"
        assert terminal["TERMINAL_SSH_PORT"] == "22222"
        assert terminal["TERMINAL_SSH_USER"] == "hermes-runner"
        assert terminal["TERMINAL_SSH_KEY"] == str(key)
        assert terminal["TERMINAL_SSH_SYNC_FILES"].lower() == "false"
        assert terminal["TERMINAL_SSH_PASSTHROUGH_ENV"].lower() == "false"
        assert terminal["TERMINAL_SSH_REMOTE_WORKSPACE_ROOT"] == _REMOTE_ROOT
        assert terminal["TERMINAL_CWD"] == str(workspace)  # local shadow pinned
        kanban_ctx = json.loads(policy.kanban_json)
        assert kanban_ctx["acer_overflow"] is True
        assert kanban_ctx["profile"] == "builder"  # worker identity unchanged

        # Without an event: policy is untouched (not ssh, no marker).
        plain = _make_ready(conn, "plain", assignee="builder", body="no marker\n")
        plain_ws = kb.workspaces_root() / plain
        _set_workspace(conn, plain, plain_ws)
        plain_task = _claim_ready(conn, plain)
        plain_policy = _policy_for(conn, plain, builder_home)
        plain_terminal = json.loads(plain_policy.terminal_json)
        assert plain_terminal.get("TERMINAL_ENV", "local") == "local"
        assert not plain_terminal.get("TERMINAL_SSH_HOST")
        assert not plain_terminal.get("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT")
        assert "acer_overflow" not in json.loads(plain_policy.kanban_json)
        assert plain_task.current_run_id is not None

        # Invalid acer-worker scope -> fail-closed refusal before the worker exists.
        bad_key = _make_key(tmp_path, "acer_worker_bad")
        bad_key.chmod(0o644)
        _acer_profile(overflow_home, tmp_path, key=str(bad_key))
        with pytest.raises(AuthorityRefusal) as excinfo:
            _policy_for(conn, tid, builder_home)
        assert excinfo.value.reason == "invalid_params"
        assert excinfo.value.field == "acer_overflow"


# ---------------------------------------------------------------------------
# Row 7: preflight ok writes event + spawns with local shadow paths
# ---------------------------------------------------------------------------


def test_dispatch_preflight_ok_writes_event_and_spawns(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    from hermes_cli.profiles import resolve_profile_env

    _acer_profile(overflow_home, tmp_path)
    builder_home = str(_subject_profile(overflow_home, "builder"))
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    calls: list[list[str]] = []
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "routed", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        local_ws = str(kb.workspaces_root() / tid)
        assert spawns == [(tid, local_ws)]
        assert res.acer_overflow_routed == [tid]
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "running"
        assert task.workspace_path == local_ws  # DB keeps the Pi-local shadow path
        events = _events(conn, tid, "acer_overflow_spawn")
        assert len(events) == 1
        assert events[0] == {
            "remote_workspace": f"{_REMOTE_ROOT}/{tid}",
            "host": "127.0.0.1", "port": 22222, "user": "hermes-runner",
            "ssh_profile": "acer-worker", "endpoint": "tunnel",
        }
        assert "key" not in json.dumps(events[0]).lower() and "/.ssh/" not in json.dumps(events[0])
        assert _event_run_ids(conn, tid, "acer_overflow_spawn") == [task.current_run_id]
        assert len(calls) == 1
        assert calls[0][-1] == f"printf ACER_SSH_OK && mkdir -p -- {_REMOTE_ROOT}/{tid}"

        policy = _policy_for(conn, tid, builder_home)
        terminal = json.loads(policy.terminal_json)
        assert terminal["TERMINAL_ENV"] == "ssh"
        assert terminal["TERMINAL_CWD"] == local_ws  # local shadow pinned in the override
        assert json.loads(policy.kanban_json)["workspace"] == local_ws
    assert resolve_profile_env("builder")


# ---------------------------------------------------------------------------
# Row 8: preflight unreachable -> deferred or base-local, no failure charge
# ---------------------------------------------------------------------------


def test_dispatch_preflight_unreachable_defers_or_local_base(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch)
    unreachable = (255, "", "ssh: connect to host 127.0.0.1 port 22222: Connection refused")

    # (a) base slot free: falls back to ONE base local spawn, no event, no failure charge.
    _seed_availability(overflow_home, available=True)
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(preflight_result=unreachable))
    spawns = _fake_default_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "unreachable-local", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert res.acer_overflow_routed == []
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "running"
        assert _events(conn, tid, "acer_overflow_spawn") == []
        assert _events(conn, tid, "acer_overflow_deferred") == []
        assert _events(conn, tid, "spawn_failed") == []
        assert conn.execute(
            "SELECT consecutive_failures FROM tasks WHERE id = ?", (tid,),
        ).fetchone()[0] == 0
        # Retire the spawned card so scenario (b) has only its own running task.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'done', worker_pid = NULL WHERE id = ?", (tid,))

    # (b) no base slot left: card stays ready, records acer_overflow_deferred, no failure charge.
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block(), max_in_progress=1))
    _seed_availability(overflow_home, available=True)
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(preflight_result=unreachable))
    spawns = _fake_default_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        _running_task(conn, "alice")
        tid = _make_ready(conn, "unreachable-defer", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == []
        assert res.acer_overflow_routed == [] and res.acer_overflow_deferred == [tid]
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready"
        assert task.consecutive_failures == 0
        deferred = _events(conn, tid, "acer_overflow_deferred")
        assert len(deferred) == 1 and deferred[0]["reason"] == "unreachable"
        assert _events(conn, tid, "acer_overflow_spawn") == []
        assert _events(conn, tid, "spawn_failed") == []


# ---------------------------------------------------------------------------
# Row 9: refused/error -> spawn_failed, never falls back local
# ---------------------------------------------------------------------------


def test_dispatch_preflight_refused_and_error_spawn_failed(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    spawns = _fake_default_spawn(monkeypatch)

    # refused (permission denied)
    monkeypatch.setattr(
        acer.subprocess, "run", _fake_ssh(preflight_result=(255, "", "Permission denied (publickey).")),
    )
    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "refused", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [] and res.acer_overflow_routed == []
        failed = _events(conn, tid, "spawn_failed")
        assert len(failed) == 1 and "acer overflow preflight:" in failed[0]["error"]
        assert "Permission denied" in failed[0]["error"]
        assert _events(conn, tid, "acer_overflow_spawn") == []
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready" and task.consecutive_failures == 1

    # refused via shim rc 69 / disarmed
    _seed_availability(overflow_home, available=True)
    monkeypatch.setattr(
        acer.subprocess, "run", _fake_ssh(preflight_result=(69, "", "bridge is disarmed for loaner")),
    )
    spawns = _fake_default_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "disarmed-refused", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [] and res.acer_overflow_routed == []
        failed = _events(conn, tid, "spawn_failed")
        assert len(failed) == 1 and "disarmed" in failed[0]["error"]
        assert _events(conn, tid, "acer_overflow_spawn") == []

    # error (ssh binary missing on PATH -> preflight status error)
    _seed_availability(overflow_home, available=True)
    monkeypatch.setattr(preflight.shutil, "which", lambda _name: None)
    spawns = _fake_default_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "error-preflight", body=_marker_body())
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [] and res.acer_overflow_routed == []
        failed = _events(conn, tid, "spawn_failed")
        assert len(failed) == 1 and "ssh binary not found" in failed[0]["error"]
        assert _events(conn, tid, "acer_overflow_spawn") == []


# ---------------------------------------------------------------------------
# Row 10: pinned retry never spawns local
# ---------------------------------------------------------------------------


def _seed_prior_spawn(conn, tid: str) -> None:
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "acer_overflow_spawn", {
            "remote_workspace": f"{_REMOTE_ROOT}/{tid}", "host": "127.0.0.1",
            "port": 22222, "user": "hermes-runner", "ssh_profile": "acer-worker",
            "endpoint": "tunnel",
        }, run_id=None)


def test_pinned_retry_never_spawns_local(overflow_home, tmp_path, all_assignees_spawnable, monkeypatch):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch)
    _forbid_ssh(monkeypatch)

    # (a) Acer unavailable (cached) + base slot free: pinned card defers, never spawns local.
    _seed_availability(overflow_home, available=False, reason="unreachable")
    spawns = _fake_default_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "pinned-unavailable", body=_marker_body())
        _seed_prior_spawn(conn, tid)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [] and res.acer_overflow_routed == []
        assert tid in res.acer_overflow_deferred
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready" and task.consecutive_failures == 0
        deferred = _events(conn, tid, "acer_overflow_deferred")
        assert len(deferred) == 1 and deferred[0]["reason"] == "unavailable"
        assert _events(conn, tid, "spawn_failed") == []

    # (b) Acer available + available cache, but per-card preflight unreachable: still deferred.
    _seed_availability(overflow_home, available=True)
    monkeypatch.setattr(
        acer.subprocess, "run",
        _fake_ssh(preflight_result=(255, "", "ssh: connect to host 127.0.0.1 port 22222: Connection refused")),
    )
    spawns = _fake_default_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "pinned-unreachable", body=_marker_body())
        _seed_prior_spawn(conn, tid)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [] and res.acer_overflow_routed == []
        assert tid in res.acer_overflow_deferred
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready" and task.consecutive_failures == 0
        assert _events(conn, tid, "acer_overflow_deferred")[-1]["reason"] == "unreachable"
        assert _events(conn, tid, "acer_overflow_spawn")  # only the seeded prior event

    # (c) Operator unpin (`ACER-LOCAL: yes`): may spawn local again, no deferred event.
    _seed_availability(overflow_home, available=False, reason="unreachable")
    _forbid_ssh(monkeypatch)
    spawns = _fake_default_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "pinned-unpinned", body="ACER-ELIGIBLE: yes\nACER-LOCAL: yes\n")
        _seed_prior_spawn(conn, tid)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert tid not in res.acer_overflow_deferred
        assert kb.get_task(conn, tid).status == "running"
        assert _events(conn, tid, "acer_overflow_deferred") == []


# Rollback/pin-escape contracts (PR #16 Fix 1) live in
# tests/hermes_cli/test_kanban_acer_overflow_rollback.py.


# ---------------------------------------------------------------------------
# Row 11: artifacts under the overflow policy
# ---------------------------------------------------------------------------


class _FakePopen:
    def __init__(self, payload: bytes, returncode: int = 0):
        self.stdout = io.BytesIO(payload)
        self.stderr = io.BytesIO(b"")
        self.returncode = returncode

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        pass


def _tar_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def test_artifacts_under_overflow_policy(overflow_home, tmp_path, monkeypatch):
    from hermes_cli.profiles import resolve_profile_env
    from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope

    _acer_profile(overflow_home, tmp_path)
    builder_home = str(_subject_profile(overflow_home, "builder"))
    _set_config(monkeypatch, _kanban())
    _ok_memory(monkeypatch)
    _forbid_ssh(monkeypatch)

    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "artifacts", body=_marker_body())
        workspace = kb.workspaces_root() / tid
        _set_workspace(conn, tid, workspace)
        task = _claim_ready(conn, tid)
        acer.record_overflow_spawn(
            conn, tid, run_id=task.current_run_id, remote_workspace=f"{_REMOTE_ROOT}/{tid}",
            host="127.0.0.1", port=22222, user="hermes-runner", ssh_profile="acer-worker",
            endpoint="tunnel",
        )
        policy = _policy_for(conn, tid, builder_home)
        declared = workspace / "out" / "report.md"
        seen: list[list[str]] = []
        payload = _tar_bytes({"out/report.md": b"overflow-artifact"})

        def fake_popen(argv, **_kwargs):
            seen.append(list(argv))
            return _FakePopen(payload)

        monkeypatch.setattr(artifacts.subprocess, "Popen", fake_popen)
        token = set_terminal_scope(json.loads(policy.terminal_json))
        try:
            updated = artifacts.fetch_ssh_completion_artifacts(
                conn, tid, {"artifacts": [str(declared)]},
            )
        finally:
            reset_terminal_scope(token)

        assert updated is not None and updated["artifacts"] == [str(declared)]
        assert declared.read_bytes() == b"overflow-artifact"
        assert updated["ssh_workspace"] == {
            "remote_workspace": f"{_REMOTE_ROOT}/{tid}", "fetched": ["out/report.md"],
        }
        assert seen, "artifact fetch must run over ssh under the overflow policy"
        assert seen[0][-1] == f"tar -cf - -C {_REMOTE_ROOT}/{tid} -- out/report.md"
        assert seen[0][seen[0].index("-i") + 1] == "127.0.0.1" or "--" in seen[0]
        assert "hermes-runner@127.0.0.1" in seen[0]
        # Without the override scope there is no ssh artifact fetch at all.
        monkeypatch.setattr(
            artifacts.subprocess, "Popen",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("local backend must not fetch ssh")),
        )
        plain = artifacts.fetch_ssh_completion_artifacts(conn, tid, {"artifacts": [str(declared)]})
        assert plain is not None and "ssh_workspace" not in plain
    assert resolve_profile_env("builder")


# ---------------------------------------------------------------------------
# Row 12: wiki-keeper never routed or overridden
# ---------------------------------------------------------------------------


def test_wiki_keeper_never_routed_or_overridden(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    wiki_home = str(_subject_profile(overflow_home, "wiki-keeper"))
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    calls: list[list[str]] = []
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "alice")
        tid = _make_ready(conn, "wiki-card", assignee="wiki-keeper", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [] and res.acer_overflow_routed == [] and res.acer_overflow_deferred == []
        assert kb.get_task(conn, tid).status == "ready"
        assert _events(conn, tid, "acer_overflow_spawn") == []
        assert _events(conn, tid, "acer_overflow_deferred") == []
        assert calls == []  # never even probed/preflighted

        # Even a forged event on a wiki-keeper run never overrides its terminal policy.
        workspace = kb.workspaces_root() / tid
        _set_workspace(conn, tid, workspace)
        task = _claim_ready(conn, tid)
        acer.record_overflow_spawn(
            conn, tid, run_id=task.current_run_id, remote_workspace=f"{_REMOTE_ROOT}/{tid}",
            host="127.0.0.1", port=22222, user="hermes-runner", ssh_profile="acer-worker",
            endpoint="tunnel",
        )
        policy = _policy_for(conn, tid, wiki_home)
        terminal = json.loads(policy.terminal_json)
        assert terminal.get("TERMINAL_ENV", "local") == "local"
        assert not terminal.get("TERMINAL_SSH_HOST")
        assert not terminal.get("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT")
        assert "acer_overflow" not in json.loads(policy.kanban_json)
    assert wiki_home


# ---------------------------------------------------------------------------
# Stage 4 (design §4.1-§4.2): pi-first spill, LAN failover, gates, lease
# ---------------------------------------------------------------------------


def _lease_path(home: Path) -> Path:
    return home / "state" / "acer-overflow" / "leases.json"


def _ssh_target(argv: list[str]) -> str:
    return argv[argv.index("--") + 1] if "--" in argv else ""


def _write_leases(cfg, entries: dict) -> None:
    path = acer.lease_ledger_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries) + "\n", encoding="utf-8")
    path.chmod(0o600)


def _lease_entry(token: str, *, run_id, endpoint="lan", host=_LAN_HOST, port=22, expires_in=3600):
    now = int(time.time())
    return {
        "run_id": run_id, "token": token, "endpoint": endpoint, "host": host, "port": port,
        "pid": 4242, "acquired_at": now, "expires_at": now + expires_in,
    }


# Row 1


def test_pi_first_local_while_base_has_room(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_lan(overflow_home)
    calls: list[list[str]] = []
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(3):
            _running_task(conn, "alice")
        tid = _make_ready(conn, "eligible-but-room", assignee="builder", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert [item[0] for item in res.spawned] == [tid]
        assert res.acer_overflow_routed == [] and res.acer_overflow_deferred == []
        assert _events(conn, tid, "acer_overflow_spawn") == []
        assert _count_running(conn) == 4  # Pi base slot consumed; routed slot untouched
        assert calls == []  # no probe, no preflight, no lease ssh
        assert not _lease_path(overflow_home).exists()


# Row 2


def test_pi_first_spills_when_global_base_full(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_lan(overflow_home)
    calls: list[list[str]] = []
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "alice")
        tid = _make_ready(conn, "spill", assignee="builder", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert res.acer_overflow_routed == [tid]
        assert _count_running(conn) == 5  # base 4 + one routed card
        assert _events(conn, tid, "acer_overflow_spawn") == [{
            "remote_workspace": f"{_REMOTE_ROOT}/{tid}",
            "host": _LAN_HOST, "port": 22, "user": "hermes-runner",
            "ssh_profile": "acer-worker", "endpoint": "lan",
        }]
        task = kb.get_task(conn, tid)
        assert _event_run_ids(conn, tid, "acer_overflow_spawn") == [task.current_run_id]
        preflight_calls = [argv for argv in calls if "mkdir -p" in argv[-1]]
        assert [_ssh_target(argv) for argv in preflight_calls] == [f"hermes-runner@{_LAN_HOST}"]
        assert _events(conn, tid, "ssh_fallback_local") == []
        ledger = json.loads(_lease_path(overflow_home).read_text(encoding="utf-8"))
        entry = ledger[tid]
        assert (entry["endpoint"], entry["host"], entry["port"]) == ("lan", _LAN_HOST, 22)
        assert entry["run_id"] == task.current_run_id
        assert entry["token"].startswith(f"hermes-acr-{tid}-")
        assert entry["expires_at"] - entry["acquired_at"] == 14400
        assert (_lease_path(overflow_home).stat().st_mode & 0o777) == 0o600


# Row 3


def test_pi_first_profile_full_spills_instead_of_skip(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_lan(overflow_home)
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh())
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(2):
            _running_task(conn, "builder")  # builder at its local per-profile cap (2)
        eligible = _make_ready(conn, "profile-full-eligible", body=_marker_body(), priority=10)
        ineligible = _make_ready(conn, "profile-full-plain", body="plain builder work\n", priority=5)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [(eligible, str(kb.workspaces_root() / eligible))]
        assert res.acer_overflow_routed == [eligible]
        assert _events(conn, eligible, "acer_overflow_spawn")[0]["endpoint"] == "lan"
        assert ineligible in [entry[0] for entry in res.skipped_per_profile_capped]
        assert kb.get_task(conn, ineligible).status == "ready"
        assert _events(conn, ineligible, "acer_overflow_spawn") == []


# Row 4


def test_pi_first_local_cap_not_inflated(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_lan(overflow_home)
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh())
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        _routed_running_task(conn)          # builder: 1 routed
        _running_task(conn, "builder")      # builder: 1 local -> DB count 2, local count 1
        tid = _make_ready(conn, "builder-local-room", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        # profile_local_run = 2 - 1 = 1 < cap 2 and base has room -> LOCAL spawn, never routed
        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert res.acer_overflow_routed == [] and res.acer_overflow_deferred == []
        assert _events(conn, tid, "acer_overflow_spawn") == []
        assert _count_running(conn) == 3  # routed card does not eat the Pi per-profile cap

        # now 2 local builder workers run: the next eligible builder is capped (and cannot route,
        # its per-profile routed slot is already held by the running routed card)
        nxt = _make_ready(conn, "builder-over-cap", body=_marker_body(), priority=10)
        res2 = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert nxt in [entry[0] for entry in res2.skipped_per_profile_capped]
        assert res2.acer_overflow_routed == []
        assert spawns == [(tid, str(kb.workspaces_root() / tid))]


# Row 5


def test_pi_first_false_restores_stage3_eager(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_stage3_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=True)
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh())
    spawns = _fake_default_spawn(monkeypatch)

    # base has room (0/4 running) and pi_first is false -> eager route, Stage 3 style
    with kbc.connect_closing() as conn:
        tid = _make_ready(conn, "eager-with-room", assignee="scout", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert res.acer_overflow_routed == [tid]
        assert _events(conn, tid, "acer_overflow_spawn")[0]["endpoint"] == "tunnel"
        assert _count_running(conn) == 1

    # per-profile inflation is back (Stage 3): the routed scout card from the first tick holds
    # the only routed slot, so this eligible builder cannot route — yet overflow is still
    # "available", which raises its local per-profile cap to 3 and spawns a third local worker.
    with kbc.connect_closing() as conn:
        for _ in range(2):
            _running_task(conn, "builder")
        eligible = _make_ready(conn, "eligible-at-cap", body=_marker_body(), priority=10)
        res2 = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert (eligible, str(kb.workspaces_root() / eligible)) in spawns
        assert res2.acer_overflow_routed == []
        assert _events(conn, eligible, "acer_overflow_spawn") == []
        assert res2.skipped_per_profile_capped == []
        assert kb.get_task(conn, eligible).status == "running"


# Row 6


def test_endpoint_order_lan_first_then_tunnel(overflow_home, tmp_path, monkeypatch):
    _acer_profile(overflow_home, tmp_path)
    cfg = acer.load_acer_overflow_config({"acer_overflow": _overflow_block()})
    calls: list[list[str]] = []
    lan_down = (255, "", "ssh: connect to host 192.168.8.231 port 22: Connection refused")
    monkeypatch.setattr(
        acer.subprocess, "run", _fake_ssh(probe_seq=[lan_down, (0, _PROBE_OK, "")], calls=calls),
    )
    state = acer.refresh_availability(cfg, now=1000)

    assert state.available is True and state.failures == 0
    assert state.endpoint == "tunnel" and (state.host, state.port) == ("127.0.0.1", 22222)
    assert state.reason == "lan:unreachable"
    assert state.expires_at == 1060
    assert len(calls) == 2
    assert _ssh_target(calls[0]) == f"hermes-runner@{_LAN_HOST}" and "-p" not in calls[0]
    assert "-o" in calls[0] and "ConnectTimeout=2" in calls[0]
    assert _ssh_target(calls[1]) == "hermes-runner@127.0.0.1"
    assert calls[1][calls[1].index("-p") + 1] == "22222"
    assert "ConnectTimeout=4" in calls[1]
    raw = json.loads(_state_path(overflow_home).read_text(encoding="utf-8"))
    assert raw["schema"] == 2 and raw["endpoint"] == "tunnel"
    assert raw["host"] == "127.0.0.1" and raw["port"] == 22222
    assert raw["mem_avail_mb"] == 4096 and raw["nproc"] == 4


# Row 7


def test_endpoint_tunnel_down_lan_up_is_available(overflow_home, tmp_path, monkeypatch):
    _acer_profile(overflow_home, tmp_path)
    cfg = acer.load_acer_overflow_config({"acer_overflow": _overflow_block()})
    calls: list[list[str]] = []
    tunnel_down = (255, "", "ssh: connect to host 127.0.0.1 port 22222: Connection refused")
    monkeypatch.setattr(
        acer.subprocess, "run", _fake_ssh(probe_seq=[(0, _PROBE_OK, ""), tunnel_down], calls=calls),
    )
    state = acer.refresh_availability(cfg, now=2000)

    assert state.available is True and state.reason == ""
    assert state.endpoint == "lan" and (state.host, state.port) == (_LAN_HOST, 22)
    assert state.expires_at == 2060
    assert len(calls) == 1  # the tunnel candidate is not even probed once LAN answers
    assert _ssh_target(calls[0]) == f"hermes-runner@{_LAN_HOST}"


# Row 8


def test_endpoint_all_down_backoff_and_defer(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    cfg = acer.load_acer_overflow_config({"acer_overflow": _overflow_block()})
    both_down = (255, "", "ssh: connect to host 127.0.0.1 port 22222: Connection refused")
    calls: list[list[str]] = []
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(probe=both_down, calls=calls))

    state = acer.refresh_availability(cfg, now=3000)
    assert state.available is False and state.disarmed is False
    assert state.reason == "lan:unreachable,tunnel:unreachable"
    assert state.failures == 1 and state.expires_at == 3000 + 60
    assert state.endpoint == "" and state.host == "" and state.port == 0
    assert len(calls) == 2

    second = acer.refresh_availability(cfg, now=3061)
    assert second.failures == 2 and second.expires_at == 3061 + 120

    # dispatch: no route, no failure charge, card stays ready (never spawn_failed)
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_availability(overflow_home, available=False, ttl=0, reason="lan:unreachable,tunnel:unreachable")
    spawns = _fake_default_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "alice")
        tid = _make_ready(conn, "all-down", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert spawns == [] and res.acer_overflow_routed == []
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready" and task.consecutive_failures == 0
        assert _events(conn, tid, "spawn_failed") == []
        assert _events(conn, tid, "acer_overflow_spawn") == []


# Row 9


def test_endpoint_disarmed_short_circuits(overflow_home, tmp_path, monkeypatch):
    _acer_profile(overflow_home, tmp_path)
    cfg = acer.load_acer_overflow_config({"acer_overflow": _overflow_block()})
    calls: list[list[str]] = []
    monkeypatch.setattr(
        acer.subprocess, "run",
        _fake_ssh(probe=(69, "", "bridge is disarmed for loaner"), calls=calls),
    )
    state = acer.refresh_availability(cfg, now=4000)

    assert state.available is False and state.disarmed is True
    assert state.reason == "disarmed" and state.endpoint == "lan"
    assert state.expires_at == 4000 + 600 and state.failures == 0
    assert len(calls) == 1  # disarmed is host-wide: the second endpoint is never probed


# Row 10


def test_preflight_and_spawn_use_cached_endpoint(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    from persistence.core.errors import AuthorityRefusal

    _acer_profile(overflow_home, tmp_path)
    builder_home = str(_subject_profile(overflow_home, "builder"))
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_lan(overflow_home)
    calls: list[list[str]] = []
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))
    _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "alice")
        tid = _make_ready(conn, "lan-routed", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert res.acer_overflow_routed == [tid]
        preflight_calls = [argv for argv in calls if "mkdir -p" in argv[-1]]
        assert len(preflight_calls) == 1
        assert _ssh_target(preflight_calls[0]) == f"hermes-runner@{_LAN_HOST}"
        assert "-p" not in preflight_calls[0]  # LAN port 22 is the ssh default
        assert "ConnectTimeout=2" in preflight_calls[0]
        events = _events(conn, tid, "acer_overflow_spawn")
        assert (events[0]["endpoint"], events[0]["host"], events[0]["port"]) == ("lan", _LAN_HOST, 22)

        policy = _policy_for(conn, tid, builder_home)
        terminal = json.loads(policy.terminal_json)
        assert terminal["TERMINAL_ENV"] == "ssh"
        assert terminal["TERMINAL_SSH_HOST"] == _LAN_HOST
        assert terminal["TERMINAL_SSH_PORT"] == "22"
        assert terminal["TERMINAL_CWD"] == str(kb.workspaces_root() / tid)

        # a payload naming an endpoint outside {profile, lan_host} is refused fail-closed
        for forged in (
            dict(events[0], host="10.9.9.9", port=22),
            dict(events[0], host=_LAN_HOST, port=22222),
        ):
            with kb.write_txn(conn):
                conn.execute(
                    "UPDATE task_events SET payload = ? WHERE task_id = ? AND kind = 'acer_overflow_spawn'",
                    (json.dumps(forged), tid),
                )
            with pytest.raises(AuthorityRefusal) as excinfo:
                _policy_for(conn, tid, builder_home)
            assert excinfo.value.reason == "invalid_params"
            assert excinfo.value.field == "acer_overflow"
        # restore the dispatcher's own payload: the policy still builds
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_events SET payload = ? WHERE task_id = ? AND kind = 'acer_overflow_spawn'",
                (json.dumps(events[0]), tid),
            )
        assert json.loads(_policy_for(conn, tid, builder_home).terminal_json)["TERMINAL_SSH_HOST"] == _LAN_HOST


# Row 11


def test_ssh_preflight_gate_skipped_for_routed_row(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    """Tunnel down / LAN up: the generic gate must not write ssh_fallback_local."""
    _acer_profile(overflow_home, tmp_path, ssh_unreachable_fallback="local")
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_lan(overflow_home)
    calls: list[list[str]] = []
    tunnel_down = (255, "", "ssh: connect to host 127.0.0.1 port 22222: Connection refused")
    monkeypatch.setattr(
        acer.subprocess, "run", _fake_ssh(calls=calls, by_host={"127.0.0.1": tunnel_down}),
    )
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "alice")
        tid = _make_ready(conn, "lan-only-route", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        assert res.acer_overflow_routed == [tid]
        assert spawns == [(tid, str(kb.workspaces_root() / tid))]
        assert _events(conn, tid, "ssh_fallback_local") == []
        assert _events(conn, tid, "acer_overflow_spawn")[0]["endpoint"] == "lan"
        assert all(_ssh_target(argv) != "hermes-runner@127.0.0.1" for argv in calls)
        assert len(calls) == 2  # per-card preflight + lease acquire, nothing else


# Row 12


def test_acer_capacity_thresholds_gate(overflow_home, tmp_path, monkeypatch):
    _acer_profile(overflow_home, tmp_path)
    cfg = acer.load_acer_overflow_config({"acer_overflow": _overflow_block()})
    _forbid_ssh(monkeypatch)  # the gates read the cached sample; no probe is allowed

    def _plan(**cache):
        _seed_lan(overflow_home, **cache)
        return acer.plan_acer_overflow(
            None, cfg=cfg, base_global=4, explicit_base=True, running_total=4,
            pressure="ok", sample=_OK_SAMPLE, now=int(time.time()),
        )

    assert _plan(mem_avail_mb=1536).available is True  # at the floor -> passes
    low = _plan(mem_avail_mb=1535)
    assert low.available is False and low.reason == "acer-low-mem" and low.overflow_room == 0
    assert _plan(load1=4.0, nproc=4).available is True  # exactly 1.0/core -> passes
    hot = _plan(load1=4.1, nproc=4)
    assert hot.available is False and hot.reason == "acer-load-high" and hot.overflow_room == 0
    busy = _plan(lock_free=False)
    assert busy.available is False and busy.reason == "admission-lock-busy"
    # transient gate answers never touch the probe failure counter or the probe TTL
    cache = acer.read_availability(cfg)
    assert cache.available is True and cache.failures == 0

    # 0 disables each threshold (rollback values)
    loose = acer.load_acer_overflow_config({"acer_overflow": _overflow_block(
        acer_min_mem_available_mb=0, acer_max_load_per_core=0.0, admission_lock=False)})
    _seed_lan(overflow_home, mem_avail_mb=1, load1=99.0, nproc=1, lock_free=False)
    ok = acer.plan_acer_overflow(
        None, cfg=loose, base_global=4, explicit_base=True, running_total=4,
        pressure="ok", sample=_OK_SAMPLE, now=int(time.time()),
    )
    assert ok.available is True and ok.overflow_room == 1


# Row 13


def test_slice_and_bus_gates(overflow_home, tmp_path, monkeypatch):
    _acer_profile(overflow_home, tmp_path)
    cfg_slice = acer.load_acer_overflow_config({"acer_overflow": _overflow_block(acer_ssh_slice=True)})
    _forbid_ssh(monkeypatch)

    def _plan(cfg, **cache):
        _seed_lan(overflow_home, **cache)
        return acer.plan_acer_overflow(
            None, cfg=cfg, base_global=4, explicit_base=True, running_total=4,
            pressure="ok", sample=_OK_SAMPLE, now=int(time.time()),
        )

    missing = _plan(cfg_slice, slice_present=False)
    assert missing.available is False and missing.reason == "slice-missing"
    no_bus = _plan(cfg_slice, slice_present=True, bus_present=False)
    assert no_bus.available is False and no_bus.reason == "bus-missing"
    assert _plan(cfg_slice).available is True

    legacy = acer.load_acer_overflow_config({"acer_overflow": _overflow_block(acer_ssh_slice=False)})
    assert _plan(legacy, slice_present=False, bus_present=False).available is True
    assert acer.effective_routed_limit(legacy) == 1  # staged slice keeps routed_limit at 1


# Row 14


def test_admission_lease_acquire_busy_release_sweep(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    cfg = acer.load_acer_overflow_config({"acer_overflow": _overflow_block()})
    calls: list[list[str]] = []
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))
    endpoint = acer.AcerEndpoint(
        name="lan", host=_LAN_HOST, port=22, user="hermes-runner", connect_timeout=2.0,
    )

    # --- acquire: command shape, ledger entry, 0600 file, TTL ---
    lease = acer.acquire_acer_lease(cfg, task_id="t_lease", endpoint=endpoint, now=5000)
    assert lease.acquired is True and lease.token.startswith("hermes-acr-t_lease-")
    assert lease.expires_at == 5000 + 14400
    acquire_cmd = calls[-1][-1]
    assert "8</run/lock/acer-hermes-job.lock" in acquire_cmd
    assert "flock -x -n -E 75" in acquire_cmd
    assert "9>>/run/lock/acer-hermes.lock" in acquire_cmd and "flock -s -n 9" in acquire_cmd
    assert f"exec -a {lease.token} sleep 14400" in acquire_cmd
    assert "LEASE_PID" in acquire_cmd
    ledger = json.loads(_lease_path(overflow_home).read_text(encoding="utf-8"))
    assert ledger["t_lease"]["host"] == _LAN_HOST and ledger["t_lease"]["port"] == 22
    assert ledger["t_lease"]["endpoint"] == "lan" and ledger["t_lease"]["pid"] == 4242
    assert ledger["t_lease"]["token"] == lease.token
    assert (_lease_path(overflow_home).stat().st_mode & 0o777) == 0o600
    assert (_lease_path(overflow_home).parent.stat().st_mode & 0o777) == 0o700

    # TTL backstop = max(lease_ttl_seconds, max_runtime_seconds + 300), clamped 600..86400
    assert acer.effective_lease_ttl(cfg, 15000) == 15300
    assert acer.effective_lease_ttl(cfg, 10 ** 6) == 86400
    assert acer.effective_lease_ttl(cfg, 10) == 14400

    # --- contention: rc 75 / LEASE_BUSY -> not acquired, no ledger entry ---
    monkeypatch.setattr(acer.subprocess, "run", _lease_block(calls=calls))
    busy = acer.acquire_acer_lease(cfg, task_id="t_busy", endpoint=endpoint, now=5000)
    assert busy.acquired is False and busy.reason == "admission-lock-busy"
    assert "t_busy" not in acer.read_leases(cfg)

    # --- release: bracket-quoted pkill + lock verify, ledger entry dropped ---
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))
    assert acer.release_acer_lease(cfg, task_id="t_lease") is True
    release_cmd = calls[-1][-1]
    assert "pkill -f '[h]ermes-acr-t_lease-" in release_cmd
    assert "flock -x -n /run/lock/acer-hermes-job.lock true" in release_cmd
    assert "t_lease" not in acer.read_leases(cfg)

    # --- sweep: done card, moved run and expired TTL released; live matching run kept ---
    with kbc.connect_closing() as conn:
        done = kb.create_task(conn, title="done", assignee="builder", workspace_kind="scratch")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (done,))
        moved = kb.create_task(conn, title="moved", assignee="builder", workspace_kind="scratch")
        assert kb.claim_task(conn, moved) is not None
        moved_run = kb.get_task(conn, moved).current_run_id
        live = kb.create_task(conn, title="live", assignee="builder", workspace_kind="scratch")
        assert kb.claim_task(conn, live) is not None
        live_run = kb.get_task(conn, live).current_run_id
        expired = kb.create_task(conn, title="expired", assignee="builder", workspace_kind="scratch")
        assert kb.claim_task(conn, expired) is not None
        expired_run = kb.get_task(conn, expired).current_run_id
        _write_leases(cfg, {
            done: _lease_entry("hermes-acr-done-1", run_id=1),
            moved: _lease_entry("hermes-acr-moved-1", run_id=(moved_run or 0) + 555),
            live: _lease_entry("hermes-acr-live-1", run_id=live_run),
            expired: _lease_entry("hermes-acr-expired-1", run_id=expired_run, expires_in=-1),
        })
        released = acer.sweep_acer_leases(conn, cfg)
        assert sorted(released) == sorted([done, moved, expired])
        assert set(acer.read_leases(cfg)) == {live}
        # retire those cards and the ledger so the dispatch-level sub-case starts from a clean base
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'done', claim_lock = NULL, worker_pid = NULL "
                "WHERE id IN (?, ?, ?)", (moved, live, expired),
            )
        _write_leases(cfg, {})

    # --- dispatch-level: busy lease defers the card without any failure charge ---
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_lan(overflow_home)
    monkeypatch.setattr(acer.subprocess, "run", _lease_block())
    spawns = _fake_default_spawn(monkeypatch)
    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "alice")
        tid = _make_ready(conn, "waits-for-lock", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert spawns == [] and res.acer_overflow_routed == []
        assert res.acer_overflow_deferred == [tid]
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready" and task.consecutive_failures == 0
        assert _events(conn, tid, "acer_overflow_deferred")[-1]["reason"] == "admission-lock-busy"
        assert _events(conn, tid, "acer_overflow_spawn") == []

        # --- pre-spawn abort: a spawn exception releases the lease immediately ---
        _seed_lan(overflow_home)
        monkeypatch.setattr(acer.subprocess, "run", _fake_ssh())

        def explode(task, workspace, *, board=None):
            raise RuntimeError("spawn refused")

        monkeypatch.setattr(kbd, "_default_spawn", explode)
        res2 = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert res2.spawned == []
        assert _events(conn, tid, "spawn_failed")
        assert tid not in acer.read_leases(cfg)


# Row 15


def test_routed_limit_clamped_by_lock_and_slice(overflow_home, tmp_path, monkeypatch):
    def cfg(**overrides):
        return acer.load_acer_overflow_config({"acer_overflow": _overflow_block(**overrides)})

    assert acer.effective_routed_limit(cfg(max_concurrent_acer_cards=2)) == 1
    assert acer.effective_routed_limit(cfg(
        max_concurrent_acer_cards=2, admission_lock=False)) == 1
    assert acer.effective_routed_limit(cfg(
        max_concurrent_acer_cards=2, acer_ssh_slice=True)) == 1
    assert acer.effective_routed_limit(cfg(
        max_concurrent_acer_cards=2, admission_lock=False, acer_ssh_slice=True)) == 2

    _acer_profile(overflow_home, tmp_path)
    _forbid_ssh(monkeypatch)
    _seed_lan(overflow_home)
    plan = acer.plan_acer_overflow(
        None, cfg=cfg(max_concurrent_acer_cards=2), base_global=4, explicit_base=True,
        running_total=4, pressure="ok", sample=_OK_SAMPLE, now=int(time.time()),
    )
    assert plan.routed_limit == 1 and plan.global_extra == 1


# Row 16


def test_config_keys_defaults_clamps(overflow_home, monkeypatch):
    base = acer.load_acer_overflow_config({"acer_overflow": {"enabled": True}})
    assert base.enabled is True and base.pi_first is True
    assert base.endpoint_order == ("lan", "tunnel")
    assert (base.lan_host, base.lan_port) == ("192.168.8.231", 22)
    assert base.lan_connect_timeout_seconds == 2.0
    assert base.tunnel_connect_timeout_seconds == 4.0
    assert base.acer_min_mem_available_mb == 1536 and base.acer_max_load_per_core == 1.0
    assert base.admission_lock is True and base.acer_ssh_slice is False
    assert (base.acer_memory_mb, base.acer_cpu_quota, base.acer_tasks_max) == (3072, 150, 256)
    assert base.lease_ttl_seconds == 14400
    assert base.lease_file == "~/.hermes/state/acer-overflow/leases.json"
    assert base.min_mem_available_mb == 1024 and base.probe_timeout_seconds == 4.0

    bad = acer.load_acer_overflow_config({"acer_overflow": {
        "enabled": True, "pi_first": "false", "admission_lock": 0, "acer_ssh_slice": 1,
        "endpoint_order": ["shadow", "LAN"], "lan_host": "bad host;rm -rf /", "lan_port": 0,
        "lan_connect_timeout_seconds": 99, "tunnel_connect_timeout_seconds": 0.01,
        "acer_min_mem_available_mb": 99999, "acer_max_load_per_core": 99.0,
        "acer_memory_mb": 1, "acer_cpu_quota": 1, "acer_tasks_max": 1,
        "lease_ttl_seconds": 1, "lease_file": "   ",
    }})
    assert bad.pi_first is True and bad.admission_lock is True and bad.acer_ssh_slice is False
    assert bad.endpoint_order == ("tunnel",)  # invalid lan_host drops lan; unknown tokens filtered
    assert bad.lan_host == "" and bad.lan_port == 1
    assert bad.lan_connect_timeout_seconds == 10.0
    assert bad.tunnel_connect_timeout_seconds == 0.5
    assert bad.acer_min_mem_available_mb == 6144 and bad.acer_max_load_per_core == 8.0
    assert (bad.acer_memory_mb, bad.acer_cpu_quota, bad.acer_tasks_max) == (512, 25, 32)
    assert bad.lease_ttl_seconds == 600
    assert bad.lease_file == "~/.hermes/state/acer-overflow/leases.json"

    # literal rollback values are honoured
    off = acer.load_acer_overflow_config({"acer_overflow": {
        "enabled": True, "pi_first": False, "admission_lock": False, "acer_ssh_slice": True,
        "endpoint_order": ["tunnel"], "lan_host": "", "acer_min_mem_available_mb": 0,
        "acer_max_load_per_core": 0.0,
    }})
    assert off.pi_first is False and off.admission_lock is False and off.acer_ssh_slice is True
    assert off.endpoint_order == ("tunnel",) and off.lan_host == ""
    assert off.acer_min_mem_available_mb == 0 and off.acer_max_load_per_core == 0.0

    # enabled is strict too: only a literal true enables
    assert acer.load_acer_overflow_config({"acer_overflow": {"enabled": "true"}}).enabled is False
    assert acer.load_acer_overflow_config({}).enabled is False

    # the shipped default block carries every new key (docs-drift reads DEFAULT_CONFIG)
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    shipped = DEFAULT_CONFIG["kanban"]["acer_overflow"]
    for key in (
        "pi_first", "endpoint_order", "lan_host", "lan_port", "lan_connect_timeout_seconds",
        "tunnel_connect_timeout_seconds", "acer_min_mem_available_mb", "acer_max_load_per_core",
        "admission_lock", "acer_ssh_slice", "acer_memory_mb", "acer_cpu_quota", "acer_tasks_max",
        "lease_ttl_seconds", "lease_file",
    ):
        assert key in shipped, key
    assert shipped["enabled"] is False and shipped["pi_first"] is True
    assert shipped["admission_lock"] is True and shipped["acer_ssh_slice"] is False
    assert shipped["endpoint_order"] == ["lan", "tunnel"]


# H3: full tick matrix


def test_full_tick_matrix_pi_first_queue(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
    _ok_memory(monkeypatch)
    _seed_lan(overflow_home)
    calls: list[list[str]] = []
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))
    spawns = _fake_default_spawn(monkeypatch)

    with kbc.connect_closing() as conn:
        for _ in range(3):
            _running_task(conn, "alice")
        ineligible = _make_ready(conn, "plain-builder", assignee="builder", body="plain work\n", priority=30)
        eligible_builder = _make_ready(conn, "eligible-builder", body=_marker_body(), priority=20)
        eligible_scout = _make_ready(conn, "eligible-scout", assignee="scout", body=_marker_body(), priority=10)
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())

        # base_left = 1: the highest-priority ineligible row takes the Pi base slot (local)
        assert next(item[0] for item in res.spawned) == ineligible
        assert spawns[0] == (ineligible, str(kb.workspaces_root() / ineligible))
        assert _events(conn, ineligible, "acer_overflow_spawn") == []
        # base is now full: the eligible builder spills (one routed slot), the scout waits
        assert res.acer_overflow_routed == [eligible_builder]
        assert _events(conn, eligible_builder, "acer_overflow_spawn")[0]["endpoint"] == "lan"
        assert kb.get_task(conn, eligible_scout).status == "ready"
        assert _events(conn, eligible_scout, "acer_overflow_spawn") == []
        assert _count_running(conn) == 5  # 3 running + 1 local base + 1 routed
        assert _events(conn, eligible_scout, "acer_overflow_deferred") == []


# H4: rollback matrix


def test_rollback_matrix(overflow_home, tmp_path, monkeypatch):
    _acer_profile(overflow_home, tmp_path)
    cfg = acer.load_acer_overflow_config({"acer_overflow": _overflow_block()})
    endpoint = acer.AcerEndpoint(name="tunnel", host="127.0.0.1", port=22222, user="hermes-runner")

    # enabled false: no probe, no lease, no state file (full no-op is covered by row 1 tests)
    assert acer.load_acer_overflow_config(
        {"acer_overflow": _overflow_block(enabled=False)}).enabled is False

    # endpoint_order ["tunnel"]: Stage 3 tunnel-only probe/preflight
    cfg_tunnel = acer.load_acer_overflow_config({
        "acer_overflow": _overflow_block(endpoint_order=["tunnel"])})
    calls: list[list[str]] = []
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))
    state = acer.refresh_availability(cfg_tunnel, now=7000)
    assert state.endpoint == "tunnel" and len(calls) == 1
    assert _ssh_target(calls[0]) == "hermes-runner@127.0.0.1"

    # admission_lock false: no lease ssh, no ledger entry
    cfg_nolock = acer.load_acer_overflow_config({
        "acer_overflow": _overflow_block(admission_lock=False)})
    result = acer.acquire_acer_lease(cfg_nolock, task_id="t_nolock", endpoint=endpoint, now=7000)
    assert result.acquired is True and result.token == ""
    assert acer.read_leases(cfg_nolock) == {}

    # acer_ssh_slice false: slice/bus gates pass regardless of the probe sample
    assert acer.capacity_gate_reason(cfg, acer.AcerAvailability(
        available=True, checked_at=1, expires_at=2, mem_avail_mb=4096, load1=0.1, nproc=4,
        admission_lock_free=True, slice_present=False, bus_present=False)) == ""

    # thresholds 0 / 0.0 disable the gate (Stage 3 availability-only gate)
    cfg_loose = acer.load_acer_overflow_config({"acer_overflow": _overflow_block(
        acer_min_mem_available_mb=0, acer_max_load_per_core=0.0, admission_lock=False)})
    assert acer.capacity_gate_reason(cfg_loose, acer.AcerAvailability(
        available=True, checked_at=1, expires_at=2, mem_avail_mb=1, load1=99.0, nproc=1,
        admission_lock_free=False, slice_present=False, bus_present=False)) == ""


# ---------------------------------------------------------------------------
# require_marker gate (config-gated opt-out of the ACER-ELIGIBLE marker)
# ---------------------------------------------------------------------------


def _scratch_card(body: str, assignee: str = "builder", **overrides):
    card = {
        "id": "t_x", "assignee": assignee, "workspace_kind": "scratch",
        "workspace_path": None, "body": body,
    }
    card.update(overrides)
    return card


def test_require_marker_default_true_still_requires_marker(overflow_home):
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    default_cfg = acer.load_acer_overflow_config({"acer_overflow": _stage3_block()})
    assert default_cfg.require_marker is True
    explicit = acer.load_acer_overflow_config({
        "acer_overflow": _stage3_block(require_marker=True)})
    assert explicit.require_marker is True

    for cfg in (default_cfg, explicit):
        assert not acer.acer_overflow_eligible(_scratch_card("plain work\n"), cfg=cfg)
        assert not acer.acer_overflow_eligible(
            _scratch_card("acer-eligible: yes\n"), cfg=cfg)
        assert acer.acer_overflow_eligible(_scratch_card(_marker_body()), cfg=cfg)

    # strict bool: only a literal false turns the marker requirement off
    for value in ("false", 0, 1, None, [], {}):
        cfg = acer.load_acer_overflow_config({
            "acer_overflow": _stage3_block(require_marker=value)})
        assert cfg.require_marker is True, value

    shipped = DEFAULT_CONFIG["kanban"]["acer_overflow"]
    assert shipped["require_marker"] is True


def test_require_marker_false_spills_unmarked_scratch_card(
    overflow_home, tmp_path, all_assignees_spawnable, monkeypatch,
):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(require_marker=True)))
    _ok_memory(monkeypatch)
    _seed_lan(overflow_home)
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh())
    spawns = _fake_default_spawn(monkeypatch)

    cfg_false = acer.load_acer_overflow_config({"acer_overflow": _overflow_block(require_marker=False)})
    assert cfg_false.require_marker is False
    assert acer.acer_overflow_eligible(_scratch_card("plain work\n"), cfg=cfg_false)
    assert acer.acer_overflow_eligible(_scratch_card("plain work\n", assignee="scout"), cfg=cfg_false)

    with kbc.connect_closing() as conn:
        for _ in range(4):
            _running_task(conn, "alice")
        tid = _make_ready(conn, "unmarked-scratch", body="plain work\n")

        # Hot reload through the per-tick config read: default require_marker still blocks it.
        res = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert res.acer_overflow_routed == [] and spawns == []
        assert _events(conn, tid, "acer_overflow_spawn") == []
        assert kb.get_task(conn, tid).status == "ready"

        # Toggling the key in config (no restart) lets the unmarked scratch card spill.
        _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(require_marker=False)))
        res2 = kbd.dispatch_once(conn, **kbd.resolve_dispatch_caps())
        assert res2.acer_overflow_routed == [tid]
        assert _events(conn, tid, "acer_overflow_spawn")[0]["endpoint"] == "lan"
        assert kb.get_task(conn, tid).status == "running"
        assert len(spawns) == 1 and spawns[0][0] == tid


def test_require_marker_false_still_enforces_other_gates(overflow_home):
    cfg = acer.load_acer_overflow_config({
        "acer_overflow": _stage3_block(require_marker=False)})
    ws = str(kb.workspaces_root() / "t_x")
    unmarked = _scratch_card("plain work\n")
    assert acer.acer_overflow_eligible(unmarked, cfg=cfg)

    # ACER-LOCAL: yes still forces Pi-local
    assert not acer.acer_overflow_eligible(
        _scratch_card("plain work\nACER-LOCAL: yes\n"), cfg=cfg)

    # deny tokens still force Pi-local
    for token in acer._DENY_TOKENS:
        assert not acer.acer_overflow_eligible(
            _scratch_card(f"plain work\nsee {token} for details\n"), cfg=cfg), token

    # foreign ~/ or /home/juozas/ paths still force Pi-local
    for foreign in (
        "~/notes.txt", "/home/juozas/notes.txt", "~/.hermes/state/x",
        "/home/juozas/.hermes/kanban/workspaces/other_task", "/home/juozas/other_dir/",
    ):
        assert not acer.acer_overflow_eligible(
            _scratch_card(f"plain work\nuse {foreign}\n"), cfg=cfg), foreign
    assert acer.acer_overflow_eligible(_scratch_card(f"plain work\nwork in {ws}\n"), cfg=cfg)
    explicit = "/home/juozas/.hermes/kanban/workspaces/custom-dir"
    assert acer.acer_overflow_eligible(
        _scratch_card(f"plain work\nwork in {explicit}\n", workspace_path=explicit), cfg=cfg)

    # non-scratch workspaces still stay on the Pi
    for kind in ("dir", "worktree", None, "", "scratch2"):
        assert not acer.acer_overflow_eligible(
            _scratch_card("plain work\n", workspace_kind=kind), cfg=cfg), kind

    # disallowed roles still stay on the Pi, even if listed in roles config
    # (D4 added reviewer to the allowlist; the remaining roles stay clamped out)
    for bad_assignee in ("wiki-keeper", "default", "researcher", "acer-worker", "Builder"):
        assert not acer.acer_overflow_eligible(
            _scratch_card("plain work\n", assignee=bad_assignee), cfg=cfg), bad_assignee
    clamped = acer.load_acer_overflow_config({"acer_overflow": _stage3_block(
        require_marker=False, roles=["reviewer", "wiki-keeper", "builder", "other"])})
    assert clamped.roles == ("reviewer", "builder")
    assert not acer.acer_overflow_eligible(
        _scratch_card("plain work\n", assignee="wiki-keeper"), cfg=clamped)
    narrow = acer.load_acer_overflow_config({"acer_overflow": _stage3_block(
        require_marker=False, roles=["builder"])})
    assert not acer.acer_overflow_eligible(
        _scratch_card("plain work\n", assignee="scout"), cfg=narrow)

    # a missing body is still not eligible (the skip covers only the marker line check)
    assert not acer.acer_overflow_eligible(_scratch_card(None), cfg=cfg)
