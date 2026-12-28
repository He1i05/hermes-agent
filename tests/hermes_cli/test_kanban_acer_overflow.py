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


def _seed_availability(home: Path, *, available=True, ttl=3600, disarmed=False, reason="", failures=0):
    now = int(time.time())
    return _write_availability(
        home, available=available, checked_at=now, expires_at=now + ttl, endpoint="tunnel",
        reason=reason, disarmed=disarmed, failures=failures,
    )


def _fake_ssh(*, probe=(0, "ACER_SSH_OK\n", ""), preflight_result=(0, "ACER_SSH_OK\n", ""), calls=None):
    def _run(argv, **_kwargs):
        if calls is not None:
            calls.append(list(argv))
        rc, out, err = preflight_result if "mkdir -p" in (argv[-1] if argv else "") else probe
        return subprocess.CompletedProcess(argv, rc, out, err)

    return _run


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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(enabled=False)))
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(enabled=False)))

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
    cfg = acer.load_acer_overflow_config({"acer_overflow": _overflow_block()})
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
        {"acer_overflow": _overflow_block(roles=["wiki-keeper", "builder", "other"])}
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


# ---------------------------------------------------------------------------
# Row 3: availability cache TTL / backoff / disarm / single-flight
# ---------------------------------------------------------------------------


def test_availability_cache_ttl_backoff_disarm(overflow_home, tmp_path, monkeypatch):
    cfg = acer.load_acer_overflow_config({"acer_overflow": _overflow_block()})
    key = _acer_profile(overflow_home, tmp_path)
    calls: list[list[str]] = []
    monkeypatch.setattr(acer.subprocess, "run", _fake_ssh(calls=calls))

    state = acer.refresh_availability(cfg, now=1000)
    assert state.available is True and state.disarmed is False
    assert state.expires_at == 1000 + 60 and state.endpoint == "tunnel"
    assert len(calls) == 1
    argv = calls[0]
    assert argv[0] == "ssh" and "BatchMode=yes" in argv and "ConnectTimeout=2" in argv
    assert argv[argv.index("-i") + 1] == str(key)
    assert argv[argv.index("-p") + 1] == "22222"
    assert argv[-2:] == ["hermes-runner@127.0.0.1", "printf ACER_SSH_OK"]
    state_path = _state_path(overflow_home)
    assert (state_path.stat().st_mode & 0o777) == 0o600
    assert (state_path.parent.stat().st_mode & 0o777) == 0o700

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
        assert "Connection refused" in state.reason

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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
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
    cfg = acer.load_acer_overflow_config({"acer_overflow": _overflow_block()})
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(), max_in_progress=None))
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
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
            "ssh_profile": "acer-worker",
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block(), max_in_progress=1))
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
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
        }, run_id=None)


def test_pinned_retry_never_spawns_local(overflow_home, tmp_path, all_assignees_spawnable, monkeypatch):
    _acer_profile(overflow_home, tmp_path)
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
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
    _set_config(monkeypatch, _kanban(acer_overflow=_overflow_block()))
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
        )
        policy = _policy_for(conn, tid, wiki_home)
        terminal = json.loads(policy.terminal_json)
        assert terminal.get("TERMINAL_ENV", "local") == "local"
        assert not terminal.get("TERMINAL_SSH_HOST")
        assert not terminal.get("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT")
        assert "acer_overflow" not in json.loads(policy.kanban_json)
    assert wiki_home
