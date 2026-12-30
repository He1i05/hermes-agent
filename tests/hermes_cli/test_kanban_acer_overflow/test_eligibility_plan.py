"""Stage 3 Acer overflow tests: eligibility matrix, availability cache, budget plan, memory guard and policy override."""

from __future__ import annotations

import fcntl
import json
import os
import pytest
from hermes_cli import kanban_acer_overflow as acer
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_ssh_preflight as preflight

from tests.hermes_cli.test_kanban_acer_overflow.helpers import (
    _OK_SAMPLE,
    _REMOTE_ROOT,
    _acer_profile,
    _claim_ready,
    _count_running,
    _event_run_ids,
    _events,
    _fake_default_spawn,
    _fake_ssh,
    _forbid_ssh,
    _kanban,
    _make_key,
    _make_ready,
    _marker_body,
    _ok_memory,
    _policy_for,
    _routed_running_task,
    _running_task,
    _seed_availability,
    _set_config,
    _set_workspace,
    _stage3_block,
    _state_path,
    _subject_profile,
    _write_availability,
)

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
# Windows footgun regression: BOM-prefixed state JSON still parses
# ---------------------------------------------------------------------------

def test_read_json_accepts_bom_prefixed_state(tmp_path):
    """Windows tooling BOMs JSON files; the availability state reader must parse them."""
    path = tmp_path / "availability.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"paused_until": 1.0}).encode("utf-8"))
    assert acer._read_json(path) == {"paused_until": 1.0}
