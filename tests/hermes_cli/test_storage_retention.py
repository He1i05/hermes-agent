"""Behaviour contracts for bounded profile cache/checkpoint retention.

Regression for the unbounded growth of ``profiles/*/cache`` and
``profiles/*/checkpoints`` on a multi-profile install. The selection functions
are pure, so each rule (keep-last-N, age cutoff, byte ceiling, exclusions) is
asserted directly; the executor test proves dry-run/apply/idempotence and the
manifest.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from hermes_cli.storage_retention import (
    CacheEntry,
    CachePolicy,
    CheckpointPolicy,
    CheckpointProject,
    HomeGcPolicy,
    LiveDatabases,
    cache_entries,
    card_id_from_name,
    format_report,
    gc_policy_from_config,
    is_database_name,
    live_database_inventory,
    live_install_stores,
    open_card_ids,
    policies_from_config,
    protected_reason,
    run_home_gc,
    run_retention,
    select_cache_evictions,
    select_checkpoint_evictions,
    select_install_evictions,
)

DAY = 86400.0
NOW = 1_800_000_000.0


def _entry(path: Path, size: int, age_days: float) -> CacheEntry:
    return CacheEntry(path=path, size=size, mtime=NOW - age_days * DAY)


def _project(index: int, age_days: float, size: int = 40) -> CheckpointProject:
    return CheckpointProject(
        ref=f"refs/hermes/{index:016x}",
        meta_path=Path(f"/store/projects/{index:016x}.json"),
        workdir=f"/work/project-{index}",
        last_touch=NOW - age_days * DAY,
        size=size,
    )


# ---------------------------------------------------------------------------
# Database / symlink / card exclusions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", [
    "state.db", "state.db-wal", "state.db-shm", "kanban.db",
    "kanban.db.pre-probe-repair", "layer2-profile.db", "session.sqlite",
    "scratch.sqlite3", "cache.sqlite-journal", "anything.db.bak",
])
def test_database_names_are_never_retention_candidates(name):
    assert is_database_name(name)


@pytest.mark.parametrize("name", [
    "scratch", "web", "terminal-output", "spillover", "probe-home.ab12",
    "validate-1796181173.txt", "plugin-catalog.json", ".last_prune",
])
def test_ordinary_cache_names_are_candidates(name):
    assert not is_database_name(name)


def test_protected_reason_covers_database_symlink_and_card(tmp_path):
    profile = tmp_path / "builder"
    profile.mkdir()
    (profile / "state.db").write_bytes(b"x")
    outside = tmp_path / "outside"
    outside.mkdir()
    (profile / "link").symlink_to(outside)
    (profile / "t_deadbeef-share4").mkdir()

    # no inventory supplied -> a database name still fails closed
    assert protected_reason(
        profile / "state.db", profile, live_card_ids=frozenset()
    ) == "live database"
    assert protected_reason(profile / "link", profile, live_card_ids=frozenset()) == "symlink"
    # board unreadable -> fail closed on every card-named entry
    assert protected_reason(
        profile / "t_deadbeef-share4", profile, live_card_ids=None
    ) == "open kanban card"
    # card still open -> protected; card finished -> eligible
    assert protected_reason(
        profile / "t_deadbeef-share4", profile, live_card_ids=frozenset({"t_deadbeef"})
    ) == "open kanban card"
    assert protected_reason(
        profile / "t_deadbeef-share4", profile, live_card_ids=frozenset()
    ) is None


def test_protected_reason_keys_on_live_identity_not_the_database_name(tmp_path):
    """A DB *copy* is eligible; only a live DB (inode/canonical path) protects a tree.

    Regression for the immortal-scratch leak: every probe/restore temp HOME
    carries a ``state.db`` copy, so a name-glob exclusion made multi-GB scratch
    dirs permanently un-reapable and the per-profile ceiling freed nothing.
    """
    hermes_home = tmp_path / ".hermes"
    profile = hermes_home / "profiles" / "builder"
    live_db = profile / "state.db"
    live_db.parent.mkdir(parents=True)
    live_db.write_bytes(b"live")
    live = live_database_inventory(hermes_home, [profile], proc_root=tmp_path / "no-proc")

    copy_dir = profile / "cache" / "scratch" / "probe-home.abcd"
    copy_dir.mkdir(parents=True)
    (copy_dir / "state.db").write_bytes(b"copy")
    linked_dir = profile / "cache" / "scratch" / "restore-linked"
    linked_dir.mkdir(parents=True)
    os.link(live_db, linked_dir / "state.db")

    assert protected_reason(copy_dir, profile, live_card_ids=frozenset(), live_databases=live) is None
    assert protected_reason(
        linked_dir, profile, live_card_ids=frozenset(), live_databases=live
    ) == "contains live database"
    assert protected_reason(
        live_db, profile, live_card_ids=frozenset(), live_databases=live
    ) == "live database"
    # the profile home itself is never a candidate
    assert protected_reason(
        profile, profile, live_card_ids=frozenset(), live_databases=live
    ) == "profile home"


def test_open_database_holder_protects_its_tree(tmp_path):
    """A live process holding a DB copy open keeps that copy's tree alive."""
    profile = tmp_path / "builder"
    profile.mkdir()
    probe = profile / "cache" / "scratch" / "in-use"
    probe.mkdir(parents=True)
    held = probe / "state.db"
    held.write_bytes(b"x")
    st = os.stat(held)
    live = LiveDatabases(
        identities=frozenset({(st.st_dev, st.st_ino)}),
        profile_homes=frozenset({os.path.realpath(profile)}),
    )

    assert protected_reason(
        probe, profile, live_card_ids=frozenset(), live_databases=live
    ) == "contains live database"


def test_cache_entries_expand_scratch_and_measure_without_following_symlinks(tmp_path):
    cache = tmp_path / "cache"
    (cache / "scratch" / "probe-a").mkdir(parents=True)
    (cache / "scratch" / "probe-a" / "data.bin").write_bytes(b"x" * 10)
    (cache / "web").mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"y" * 1000)
    (cache / "scratch" / "probe-a" / "link").symlink_to(outside)

    entries = {e.path.name: e for e in cache_entries(cache)}
    assert set(entries) == {"probe-a", "web"}
    assert entries["probe-a"].size == 10  # the symlinked 1000 bytes are not counted


def test_open_card_ids_reads_board_and_fails_closed(tmp_path):
    import sqlite3

    db = tmp_path / "kanban.db"
    conn = sqlite3.connect(db)
    conn.execute("create table tasks (id text, status text)")
    conn.executemany("insert into tasks values (?, ?)", [
        ("t_done0001", "done"), ("t_arch0002", "archived"),
        ("t_open0003", "blocked"), ("t_run00004", "running"),
    ])
    conn.commit()
    conn.close()

    assert open_card_ids(db) == frozenset({"t_open0003", "t_run00004"})
    assert open_card_ids(tmp_path / "missing.db") is None


@pytest.mark.parametrize("name,expected", [
    ("t_deadbeef", "t_deadbeef"),
    ("t_deadbeef-share4", "t_deadbeef"),
    ("t_deadbeef_scratch.py", "t_deadbeef"),
    ("t_deadbeef.txt", "t_deadbeef"),
    ("hermes-verify-t_deadbeef-x.py", "t_deadbeef"),
    ("probe_t_deadbeef.bak", "t_deadbeef"),
])
def test_card_id_is_a_delimited_token_anywhere_in_the_name(name, expected):
    assert card_id_from_name(name) == expected


@pytest.mark.parametrize("name", [
    "attempt_deadbeef",   # preceded by a letter, not a whole token
    "t_deadbeefg",        # a 9th alphanumeric char means the id is not delimited
    "t_deadbee",          # too short to be an id
    "scratch", "probe-home.abcd",
])
def test_names_without_a_card_token_are_ignored(name):
    assert card_id_from_name(name) is None


@pytest.mark.parametrize("name", [
    "t_deadbeef_scratch.py",
    "hermes-verify-t_deadbeef-x.py",
])
def test_protected_reason_covers_underscore_and_prefixed_card_names(tmp_path, name):
    profile = tmp_path / "builder"
    profile.mkdir()
    entry = profile / name
    entry.write_text("probe", encoding="utf-8")

    # a live card protects every naming shape of its id
    assert protected_reason(
        entry, profile, live_card_ids=frozenset({"t_deadbeef"})
    ) == "open kanban card"
    # board unreadable -> fail closed
    assert protected_reason(entry, profile, live_card_ids=None) == "open kanban card"
    # done/archived counterpart is eligible again
    assert protected_reason(entry, profile, live_card_ids=frozenset()) is None


# ---------------------------------------------------------------------------
# Cache selection
# ---------------------------------------------------------------------------

def test_cache_age_cutoff_evicts_only_entries_past_max_age():
    entries = [
        _entry(Path("/c/old"), 100, age_days=20),
        _entry(Path("/c/recent"), 100, age_days=3),
        _entry(Path("/c/mid"), 100, age_days=13),
    ]
    victims, before, after = select_cache_evictions(
        entries, CachePolicy(max_age_days=14, min_age_hours=6, max_bytes=0), now=NOW
    )
    assert [v.path.name for v in victims] == ["old"]
    assert (before, after) == (300, 200)


def test_cache_ceiling_evicts_oldest_first_until_under_cap():
    entries = [
        _entry(Path("/c/a-oldest"), 50, age_days=5),
        _entry(Path("/c/b"), 50, age_days=4),
        _entry(Path("/c/c"), 50, age_days=3),
        _entry(Path("/c/d-newest"), 50, age_days=2),
    ]
    victims, before, after = select_cache_evictions(
        entries,
        CachePolicy(max_age_days=0, min_age_hours=1, max_bytes=120),
        now=NOW,
    )
    assert [v.path.name for v in victims] == ["a-oldest", "b"]
    assert (before, after) == (200, 100)


def test_cache_ceiling_never_touches_entries_younger_than_min_age():
    entries = [
        _entry(Path("/c/young-1"), 100, age_days=0.1),
        _entry(Path("/c/young-2"), 100, age_days=0.2),
    ]
    victims, _before, after = select_cache_evictions(
        entries, CachePolicy(max_age_days=14, min_age_hours=6, max_bytes=1), now=NOW
    )
    assert victims == []
    assert after == 200


def test_cache_selection_respects_protected_paths():
    entries = [
        _entry(Path("/c/state.db"), 500, age_days=90),
        _entry(Path("/c/old-probe"), 500, age_days=90),
    ]
    victims, _before, _after = select_cache_evictions(
        entries,
        CachePolicy(max_age_days=14, min_age_hours=6, max_bytes=0),
        now=NOW,
        protected=frozenset({"/c/state.db"}),
    )
    assert [v.path.name for v in victims] == ["old-probe"]


# ---------------------------------------------------------------------------
# Checkpoint selection
# ---------------------------------------------------------------------------

def test_checkpoint_keeps_last_n_projects():
    projects = [_project(i, age_days=float(i)) for i in range(1, 9)]  # 1d .. 8d old
    victims, _remaining = select_checkpoint_evictions(
        projects,
        CheckpointPolicy(keep_last_projects=5, max_age_days=7, min_keep_hours=0, max_bytes=0),
        now=NOW,
    )
    evicted = {v.detail for v in victims}
    assert evicted == {"refs/hermes/0000000000000008"}  # only the 8-day-old one is past 7d
    newest_five = {p.ref for p in projects[:4]}  # indexes 1..4, ages 1..4d
    assert not (evicted & newest_five)


def test_checkpoint_age_cutoff_beyond_keep_last():
    projects = [_project(i, age_days=float(i * 5)) for i in range(1, 5)]  # 5,10,15,20d
    victims, _remaining = select_checkpoint_evictions(
        projects,
        CheckpointPolicy(keep_last_projects=2, max_age_days=7, min_keep_hours=0, max_bytes=0),
        now=NOW,
    )
    assert {v.detail for v in victims} == {
        "refs/hermes/0000000000000003", "refs/hermes/0000000000000004",
    }


def test_checkpoint_ceiling_drops_oldest_beyond_keep_last():
    projects = [_project(i, age_days=float(i), size=40) for i in range(1, 6)]  # 5 x 40
    victims, remaining = select_checkpoint_evictions(
        projects,
        CheckpointPolicy(keep_last_projects=1, max_age_days=0, min_keep_hours=0, max_bytes=100),
        now=NOW,
    )
    # 200 -> drop oldest 3 (120 bytes) to reach 80 <= 100
    assert [v.detail for v in victims] == [
        "refs/hermes/0000000000000005",
        "refs/hermes/0000000000000004",
        "refs/hermes/0000000000000003",
    ]
    assert remaining == 80


def test_checkpoint_ceiling_keeps_recent_projects_even_over_cap():
    projects = [_project(i, age_days=0.1 * i, size=900) for i in range(1, 4)]
    victims, remaining = select_checkpoint_evictions(
        projects,
        CheckpointPolicy(keep_last_projects=1, max_age_days=0, min_keep_hours=12, max_bytes=1),
        now=NOW,
    )
    assert victims == []  # every project was touched within min_keep_hours
    assert remaining == 2700


# ---------------------------------------------------------------------------
# Executor: manifest, dry-run, apply, idempotence
# ---------------------------------------------------------------------------

def _profile_tree(tmp_path: Path) -> Path:
    profile = tmp_path / "profiles" / "alpha"
    profile.mkdir(parents=True)
    (profile / "state.db").write_bytes(b"live")
    scratch = profile / "cache" / "scratch"
    # a probe home carrying a COPY of live state.db: it is not live, so it ages out
    old = scratch / "probe-old"
    old.mkdir(parents=True)
    (old / "state.db").write_bytes(b"copy")
    (old / "big.bin").write_bytes(b"x" * 4096)
    # young scratch content stays
    junk = scratch / "probe-junk"
    junk.mkdir(parents=True)
    (junk / "big.bin").write_bytes(b"x" * 2048)
    # a hardlink to the LIVE database is live: the tree must survive
    linked = scratch / "probe-linked"
    linked.mkdir(parents=True)
    os.link(profile / "state.db", linked / "state.db")
    (profile / "cache" / "web").mkdir(parents=True)
    (profile / "cache" / "web" / "page.html").write_bytes(b"p" * 100)
    os.utime(old, (NOW - 5 * DAY, NOW - 5 * DAY))
    os.utime(linked, (NOW - 5 * DAY, NOW - 5 * DAY))
    os.utime(junk, (NOW - 2 * DAY, NOW - 2 * DAY))
    os.utime(profile / "cache" / "web", (NOW - DAY, NOW - DAY))
    # The eviction clock reads the CONTENT mtimes of a scratch entry, so the
    # files have to carry the same age the directory does: written above at
    # wall-clock time they would look decades old against NOW.
    for entry, age_days in ((old, 5), (junk, 2)):
        stamp = (NOW - age_days * DAY, NOW - age_days * DAY)
        for child in entry.iterdir():
            os.utime(child, stamp)
    return profile


def _policy() -> tuple[CachePolicy, CheckpointPolicy]:
    return (
        # the byte ceiling is exercised by its own tests: here only the doors of
        # the age rule (14d for cache, 3d for scratch) matter
        CachePolicy(max_age_days=14, min_age_hours=0.0, max_bytes=0,
                    scratch_max_age_days=3),
        CheckpointPolicy(keep_last_projects=5, max_age_days=7, min_keep_hours=0, max_bytes=0),
    )


def test_executor_dry_run_writes_manifest_and_deletes_nothing(tmp_path):
    profile = _profile_tree(tmp_path)
    cache_policy, checkpoint_policy = _policy()
    manifest = tmp_path / "manifest.dryrun.txt"

    report = run_retention(
        tmp_path / "profiles",
        cache_policy=cache_policy,
        checkpoint_policy=checkpoint_policy,
        dry_run=True,
        manifest_path=manifest,
        now=NOW,
    )

    assert report.dry_run is True
    assert (profile / "cache" / "web" / "page.html").exists()
    assert (profile / "cache" / "scratch" / "probe-old" / "state.db").exists()
    text = manifest.read_text(encoding="utf-8")
    assert "DRY RUN" in text
    # the previously-immortal probe home is now a candidate: its state.db is a copy
    assert "probe-old" in text
    assert "older than 3 days" in text
    # young scratch content and the live-database hardlink are not
    assert "probe-junk" not in text
    assert "probe-linked" not in text
    assert "removed\t" not in text


def test_executor_apply_deletes_evicts_and_is_idempotent(tmp_path):
    profile = _profile_tree(tmp_path)
    cache_policy, checkpoint_policy = _policy()
    manifest = tmp_path / "manifest.txt"
    kwargs = dict(
        cache_policy=cache_policy,
        checkpoint_policy=checkpoint_policy,
        dry_run=False,
        manifest_path=manifest,
        now=NOW,
    )

    first = run_retention(tmp_path / "profiles", **kwargs)

    assert first.cache_removed > 0
    assert not (profile / "cache" / "scratch" / "probe-old").exists()
    assert (profile / "cache" / "scratch" / "probe-junk" / "big.bin").exists()
    # the tree holding a live database's inode survives
    assert (profile / "cache" / "scratch" / "probe-linked" / "state.db").exists()
    assert "removed\tcache\talpha" in manifest.read_text(encoding="utf-8")

    second = run_retention(tmp_path / "profiles", **kwargs)
    assert second.cache_removed == 0
    assert second.removed_paths == 0


def test_run_retention_never_plans_the_profile_home_or_its_live_state_db(tmp_path):
    profile = _profile_tree(tmp_path)
    cache_policy, checkpoint_policy = _policy()
    manifest = tmp_path / "manifest.txt"

    run_retention(
        tmp_path / "profiles",
        cache_policy=cache_policy,
        checkpoint_policy=checkpoint_policy,
        dry_run=False,
        manifest_path=manifest,
        now=NOW,
    )

    assert profile.is_dir()
    assert (profile / "state.db").read_bytes() == b"live"


def test_executor_keeps_live_card_scratch_in_every_name_shape(tmp_path):
    """A running card's scratch survives APPLY whether its name uses ``_`` or a prefix."""
    import sqlite3

    profile = tmp_path / "profiles" / "alpha"
    scratch = profile / "cache" / "scratch"
    scratch.mkdir(parents=True)
    live = ("t_c327966a_underscore.txt", "hermes-verify-t_c327966a-x.py")
    finished = ("t_deadbeef_underscore.txt", "hermes-verify-t_deadbeef-x.py")
    for name in live + finished:
        (scratch / name).write_bytes(b"x" * 100)
        os.utime(scratch / name, (NOW - 2 * DAY, NOW - 2 * DAY))

    db = tmp_path / "kanban.db"
    conn = sqlite3.connect(db)
    conn.execute("create table tasks (id text, status text)")
    conn.executemany("insert into tasks values (?, ?)", [
        ("t_c327966a", "running"), ("t_deadbeef", "done"),
    ])
    conn.commit()
    conn.close()

    report = run_retention(
        tmp_path / "profiles",
        cache_policy=CachePolicy(max_age_days=0, min_age_hours=0, max_bytes=1),
        checkpoint_policy=CheckpointPolicy(max_age_days=0, min_keep_hours=0, max_bytes=0),
        dry_run=False,
        manifest_path=tmp_path / "manifest.txt",
        kanban_db=db,
        now=NOW,
    )

    assert {p.name for p in scratch.iterdir()} == set(live)
    assert report.cache_removed == 200


def test_policies_from_config_reads_knobs_and_falls_back():
    cache_policy, checkpoint_policy = policies_from_config({
        "caches": {"max_age_days": 3, "min_age_hours": 1, "max_profile_mb": 10,
                   "scratch_max_age_days": 2},
        "checkpoints": {"keep_last_projects": 2, "max_age_days": 4,
                        "min_keep_hours": 2, "max_profile_mb": 20},
    })
    assert cache_policy == CachePolicy(
        max_age_days=3.0, min_age_hours=1.0, max_bytes=10 * 1024 * 1024,
        scratch_max_age_days=2.0,
    )
    assert checkpoint_policy == CheckpointPolicy(
        keep_last_projects=2, max_age_days=4.0, min_keep_hours=2.0, max_bytes=20 * 1024 * 1024,
    )
    defaults = policies_from_config(None)
    assert defaults[0].max_age_days == 14
    assert defaults[0].scratch_max_age_days == 3
    assert defaults[0].max_bytes == 2048 * 1024 * 1024
    assert defaults[1].keep_last_projects == 5


def test_gc_policy_from_config_reads_knobs_and_falls_back():
    policy = gc_policy_from_config({
        "gc": {"keep_installs": 1, "installs_min_age_hours": 2,
               "throwaway_max_age_days": 5, "throwaway_min_age_hours": 1,
               "sweep_installs": False, "sweep_throwaways": "false"},
    })

    assert policy == HomeGcPolicy(
        keep_installs=1, installs_min_age_hours=2.0, throwaway_min_age_days=5.0,
        throwaway_min_age_hours=1.0, sweep_installs=False, sweep_throwaways=False,
    )
    assert gc_policy_from_config(None) == HomeGcPolicy()


# ---------------------------------------------------------------------------
# Home-level GC: install stores, throwaways, registered worktrees
# ---------------------------------------------------------------------------

def _dir_entry(path: Path, age_days: float, size: int = 10) -> CacheEntry:
    path.mkdir(parents=True, exist_ok=True)
    (path / "blob.bin").write_bytes(b"x" * size)
    os.utime(path, (NOW - age_days * DAY, NOW - age_days * DAY))
    return CacheEntry(path=path, size=size, mtime=NOW - age_days * DAY)


def test_install_selection_keeps_live_store_and_newest(tmp_path):
    stores = [
        _dir_entry(tmp_path / "live", age_days=40),
        _dir_entry(tmp_path / "newest", age_days=1),
        _dir_entry(tmp_path / "second", age_days=2),
        _dir_entry(tmp_path / "third", age_days=3),
        _dir_entry(tmp_path / "old", age_days=5),
    ]
    policy = HomeGcPolicy(keep_installs=2, installs_min_age_hours=6)

    victims = select_install_evictions(
        stores, policy, now=NOW, live=frozenset({"live"}),
    )

    assert {v.path.name for v in victims} == {"third", "old"}


def test_install_selection_never_touches_a_young_store(tmp_path):
    stores = [
        _dir_entry(tmp_path / "a", age_days=1),
        _dir_entry(tmp_path / "b", age_days=2),
        _dir_entry(tmp_path / "just-written", age_days=0.01),  # 14 minutes
    ]
    victims = select_install_evictions(
        stores, HomeGcPolicy(keep_installs=0, installs_min_age_hours=6), now=NOW,
    )

    # a store fetched minutes ago may still be mid-activation: never removed
    assert [v.path.name for v in victims] == ["a", "b"]


def test_live_install_store_covers_the_running_interpreter(tmp_path, monkeypatch):
    """Explicit & advisory signals: this process's own prefix is live even without /proc."""
    import sys

    installs = tmp_path / "installs"
    running = installs / "running-store" / "venv"
    running.mkdir(parents=True)
    monkeypatch.setattr(sys, "prefix", str(running))

    assert live_install_stores(
        installs, tmp_path, proc_root=tmp_path / "no-proc",
    ) == frozenset({"running-store"})


def test_run_home_gc_sweeps_installs_and_unowned_throwaways_only(tmp_path):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    for name in ("s1", "s2", "s3", "s4"):
        _dir_entry(hermes_home / "installs" / name, age_days=float(int(name[-1]) + 1))
    _dir_entry(tmp_path / "tmp-review-old", age_days=10)
    _dir_entry(tmp_path / "tmp-clones", age_days=1)
    _dir_entry(hermes_home / "generation-pool", age_days=10)
    _dir_entry(hermes_home / "work" / "recovery-fix", age_days=10)
    _dir_entry(hermes_home / "kanban" / "workspaces" / "t_keepme00", age_days=30)

    report = run_home_gc(
        hermes_home,
        policy=HomeGcPolicy(
            keep_installs=2, installs_min_age_hours=0,
            throwaway_min_age_days=3, throwaway_min_age_hours=0,
        ),
        dry_run=False,
        manifest_path=tmp_path / "manifest.txt",
        now=NOW,
        proc_root=tmp_path / "no-proc",
    )

    remaining = {p.name for p in (hermes_home / "installs").iterdir()}
    assert remaining == {"s1", "s2"}          # the two newest survive
    assert report.installs_removed == 2
    assert not (tmp_path / "tmp-review-old").exists()
    assert (tmp_path / "tmp-clones").exists()  # younger than the window
    assert not (hermes_home / "generation-pool").exists()
    assert not (hermes_home / "work" / "recovery-fix").exists()
    # a card workspace belongs to the kanban gc, never this sweep
    assert (hermes_home / "kanban" / "workspaces" / "t_keepme00").exists()
    assert report.throwaways_removed == 3
    assert "home GC" in (tmp_path / "manifest.txt").read_text(encoding="utf-8")
    assert report.errors == ()


def _git_repo(root: Path) -> None:
    import subprocess

    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    subprocess.run(["git", "init", "-q", str(root)], check=True, env=env)
    (root / "a.txt").write_text("a", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "a.txt"], check=True, env=env)
    subprocess.run(
        ["git", "-C", str(root), "commit", "-qm", "init"], check=True, env=env,
    )


def test_run_home_gc_never_removes_a_registered_worktree(tmp_path):
    import subprocess

    repo = tmp_path / "hermes-agent"
    repo.mkdir()
    _git_repo(repo)
    registered = repo / ".worktrees" / "registered"
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "-q", str(registered), "-b", "side"],
        check=True, capture_output=True, text=True,
    )
    orphan = repo / ".worktrees" / "orphan"
    orphan.mkdir(parents=True)
    (orphan / "leftover.txt").write_text("x", encoding="utf-8")
    for path in (registered, orphan):
        os.utime(path, (NOW - 30 * DAY, NOW - 30 * DAY))

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    report = run_home_gc(
        hermes_home,
        policy=HomeGcPolicy(throwaway_min_age_days=3, throwaway_min_age_hours=0),
        dry_run=False,
        repo_root=repo,
        now=NOW,
        proc_root=tmp_path / "no-proc",
    )

    assert registered.is_dir()
    assert not orphan.exists()
    assert report.throwaways_removed == 1
    listed = subprocess.run(
        ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
        check=True, capture_output=True, text=True,
    ).stdout
    assert str(registered) in listed


# ---------------------------------------------------------------------------
# Content-age clock (t_4fd02f97) and per-scratch-root byte cap
#
# A scratch entry's directory mtime only moves when a DIRECT child is created,
# deleted or renamed, so a probe HOME whose content dates from months ago looked
# fresh after one child was rewritten. The eviction clock now reads the newest
# regular-file mtime in the subtree (`clock: content`), and each profile's
# `cache/scratch` is additionally capped by `scratch_cap_mb`. Fixtures below are
# always stamped from NOW, never from `time.time()`.
# ---------------------------------------------------------------------------


def _stamp(path: Path, age_seconds: float) -> None:
    os.utime(path, (NOW - age_seconds, NOW - age_seconds))


def _probe_home(cache: Path, name: str, *, files: int = 4, bytes_each: int = 1024,
                content_age: float, dir_age: float) -> Path:
    entry = cache / "scratch" / name
    entry.mkdir(parents=True)
    for index in range(files):
        (entry / f"content-{index:03d}.bin").write_bytes(b"x" * bytes_each)
    for child in entry.iterdir():
        _stamp(child, content_age)
    _stamp(entry, dir_age)  # last: the directory clock must be the "fresh" one
    return entry


def test_red_fresh_directory_with_stale_content_is_evicted(tmp_path):
    """RED on the directory clock: an 18 h old directory hid 100-day old content.

    Uses only the pre-existing API (``cache_entries(cache)``, a default
    ``CachePolicy``) so this test fails on the legacy revision with a plain
    assertion (``[] == ["probe-fresh-dir-old-content"]``), not an import error.
    """
    cache = tmp_path / "cache"
    _probe_home(
        cache, "probe-fresh-dir-old-content",
        content_age=100 * DAY, dir_age=18 * 3600,
    )

    entries = cache_entries(cache)
    victims, before, after = select_cache_evictions(entries, CachePolicy(), now=NOW)

    assert [v.path.name for v in victims] == ["probe-fresh-dir-old-content"]
    assert (before, after) == (entries[0].size, 0)


def test_clock_reads_the_newest_content_write_not_the_directory(tmp_path):
    cache = tmp_path / "cache"
    entry = _probe_home(
        cache, "probe-fresh-dir-old-content",
        content_age=100 * DAY, dir_age=18 * 3600,
    )
    # one archived file must not make a live tree look dead: newest, not oldest
    archived = entry / "archived.bin"
    archived.write_bytes(b"z" * 16)
    _stamp(archived, 300 * DAY)
    _stamp(entry, 18 * 3600)  # creating the child above moved the directory mtime

    entries = cache_entries(cache)
    assert len(entries) == 1
    scanned = entries[0]
    assert scanned.scratch is True
    assert scanned.scan_complete is True
    assert scanned.newest_mtime == pytest.approx(NOW - 100 * DAY)
    assert scanned.oldest_mtime == pytest.approx(NOW - 300 * DAY)
    assert scanned.mtime == pytest.approx(NOW - 18 * 3600)  # the TOCTOU guard clock
    assert scanned.size == 4 * 1024 + 16

    victims, before, after = select_cache_evictions(entries, CachePolicy(), now=NOW)
    assert [v.path.name for v in victims] == ["probe-fresh-dir-old-content"]
    assert (before, after) == (scanned.size, 0)


def test_clock_dir_reproduces_the_legacy_behaviour(tmp_path):
    cache = tmp_path / "cache"
    _probe_home(cache, "probe-fresh-dir-old-content", content_age=100 * DAY, dir_age=18 * 3600)

    entries = cache_entries(cache)
    victims, before, after = select_cache_evictions(
        entries, CachePolicy(clock="dir"), now=NOW
    )

    assert victims == []
    assert after == before


def test_red_per_root_cap_sheds_oldest_content_first(tmp_path):
    """RED: the two clocks pick different victims under the same byte cap.

    The cap is 80 B against 120 B of scratch; every entry is INSIDE the 3-day
    age window, so only the cap can fire. Content order evicts ``b1`` (dir 30 h)
    while the directory clock would evict ``b2`` (dir 70 h) — asserting the
    victim's identity is what keeps a directory-mtime implementation red.
    """
    cache = tmp_path / "cache"
    layout = (
        ("b1-dir-fresh-content-oldest", 30 * 3600, 2.9 * DAY),
        ("b2-oldest-dir", 70 * 3600, 2.0 * DAY),
        ("b3-middle", 50 * 3600, 2.5 * DAY),
    )
    for name, dir_age, content_age in layout:
        _probe_home(cache, name, files=1, bytes_each=40,
                    content_age=content_age, dir_age=dir_age)

    policy = CachePolicy(
        max_age_days=14, scratch_max_age_days=3, min_age_hours=6,
        max_bytes=2048 * 1024 * 1024, scratch_cap_bytes=80,
    )
    entries = cache_entries(cache)
    victims, before, after = select_cache_evictions(entries, policy, now=NOW)

    assert [v.path.name for v in victims] == ["b1-dir-fresh-content-oldest"]
    assert (before, after) == (120, 80)
    assert "scratch root over 80 B" in victims[0].reason

    legacy, _legacy_before, _legacy_after = select_cache_evictions(
        entries, CachePolicy(
            max_age_days=14, scratch_max_age_days=3, min_age_hours=6,
            max_bytes=2048 * 1024 * 1024, scratch_cap_bytes=80, clock="dir",
        ),
        now=NOW,
    )
    assert [v.path.name for v in legacy] == ["b2-oldest-dir"]


def test_cap_counts_protected_entries_but_never_deletes_them(tmp_path):
    """An impossible cap must still skip the live-database tree (spec §3.2)."""
    profile = tmp_path / "profiles" / "alpha"
    profile.mkdir(parents=True)
    (profile / "state.db").write_bytes(b"live")
    cache = profile / "cache"
    entry = _probe_home(
        cache, "probe-home-with-state-db", files=3, bytes_each=16,
        content_age=30 * DAY, dir_age=200 * 3600,
    )
    db = entry / "state.db"
    db.write_bytes(b"copy")
    db_st = os.lstat(db)
    live = LiveDatabases(
        identities=frozenset({(db_st.st_dev, db_st.st_ino)}),
        paths=frozenset({os.path.realpath(db)}),
        profile_homes=frozenset({os.path.realpath(profile)}),
    )
    assert protected_reason(
        entry, profile, live_card_ids=frozenset(), live_databases=live,
    ) == "contains live database"

    entries = cache_entries(cache)
    assert [e.path.name for e in entries] == ["probe-home-with-state-db"]
    victims, before, after = select_cache_evictions(
        entries, CachePolicy(scratch_cap_bytes=1),  # a cap that cannot be met
        now=NOW, protected=frozenset({str(entry)}),
    )
    assert victims == []
    assert after == before


def test_min_age_floor_beats_the_content_clock(tmp_path):
    """A directory created/refreshed an hour ago is hands-off, however old its content."""
    cache = tmp_path / "cache"
    _probe_home(cache, "young", files=1, bytes_each=4, content_age=90 * DAY, dir_age=3600)

    entries = cache_entries(cache)
    assert entries[0].newest_mtime == pytest.approx(NOW - 90 * DAY)

    for policy in (CachePolicy(), CachePolicy(scratch_cap_bytes=1)):
        victims, before, after = select_cache_evictions(entries, policy, now=NOW)
        assert victims == []
        assert after == before


def test_protected_root_over_the_cap_terminates_without_deleting():
    """A root that is over cap because every entry is protected must not loop."""
    entries = [
        CacheEntry(
            path=Path(f"/c/p{index}-live"), size=10 * 1024 * 1024,
            mtime=NOW - 5 * DAY, scratch=True, newest_mtime=NOW - 30 * DAY,
        )
        for index in range(4)
    ]
    protected = frozenset(str(entry.path) for entry in entries)
    policy = CachePolicy(max_age_days=0, min_age_hours=0, max_bytes=1, scratch_cap_bytes=1)

    victims, before, after = select_cache_evictions(
        entries, policy, now=NOW, protected=protected
    )
    assert victims == []
    assert after == before
    # idempotent: the second sweep plans nothing either (a `while` rewrite hangs here)
    assert select_cache_evictions(entries, policy, now=NOW, protected=protected)[0] == []


def test_age_rule_and_cap_never_evict_the_same_entry_twice():
    entries = [
        CacheEntry(path=Path("/c/a"), size=100, mtime=NOW - 40 * DAY,
                   scratch=True, newest_mtime=NOW - 30 * DAY),
        CacheEntry(path=Path("/c/b"), size=100, mtime=NOW - 40 * DAY,
                   scratch=True, newest_mtime=NOW - 30 * DAY),
    ]
    policy = CachePolicy(scratch_max_age_days=3, max_bytes=0, scratch_cap_bytes=100)

    victims, before, after = select_cache_evictions(entries, policy, now=NOW)

    assert [v.path.name for v in victims] == ["a", "b"]  # no duplicate
    assert before - after == sum(v.size for v in victims) == 200


def test_empty_scratch_entry_ages_on_the_directory_mtime_and_never_the_cap(tmp_path):
    cache = tmp_path / "cache"
    entry = cache / "scratch" / "empty-entry"
    entry.mkdir(parents=True)
    _stamp(entry, 30 * DAY)

    entries = cache_entries(cache)
    scanned = entries[0]
    assert scanned.size == 0
    assert scanned.newest_mtime is None  # no regular file: directory-mtime fallback
    assert scanned.scan_complete is True

    victims, before, after = select_cache_evictions(entries, CachePolicy(), now=NOW)
    assert [v.path.name for v in victims] == ["empty-entry"]
    assert (before, after) == (0, 0)

    capped, _before, _after = select_cache_evictions(
        entries,
        CachePolicy(max_age_days=0, scratch_max_age_days=0, scratch_cap_bytes=1),
        now=NOW,
    )
    assert capped == []  # frees nothing: never consumes a cap slot


def test_truncated_walk_falls_back_to_the_directory_clock(tmp_path):
    cache = tmp_path / "cache"
    entry = _probe_home(
        cache, "huge", files=5, bytes_each=1024 * 1024,
        content_age=100 * DAY, dir_age=3600,
    )

    policy = CachePolicy(content_walk_max_nodes=1)  # forces truncation
    entries = cache_entries(cache, policy)
    scanned = entries[0]

    assert scanned.scan_complete is False
    assert scanned.newest_mtime is None
    assert scanned.size <= 5 * 1024 * 1024  # a lower bound, never an overstatement

    victims, before, after = select_cache_evictions(entries, policy, now=NOW)
    assert victims == []  # 1 h old directory: inside the 6 h floor, and not older than 3 d
    assert after == before
    assert entry.is_dir()


def test_scan_node_cap_is_bounded(tmp_path):
    from hermes_cli.storage_retention import _WalkBudget, _scan_entry

    entry = tmp_path / "huge"
    entry.mkdir()
    for index in range(5):
        (entry / f"f{index}.bin").write_bytes(b"x" * 16)

    policy = CachePolicy(content_walk_max_nodes=1)
    scan = _scan_entry(entry, policy, _WalkBudget(policy))

    assert scan.complete is False
    assert scan.nodes <= policy.content_walk_max_nodes + 1


def test_sweep_node_budget_does_not_grow_with_the_entry_count(tmp_path):
    """The shared budget is per SWEEP: entries past exhaustion must not each
    spend one node, or the bound becomes ``max_nodes + 1 + N_entries``.

    a74b02eb walked the root of every remaining entry (measured 1,059 nodes for
    ``max_nodes=1000`` over 60 entries). Refusing to start keeps it bounded.
    """
    from hermes_cli.storage_retention import _WalkBudget, _scan_entry

    policy = CachePolicy(content_walk_max_nodes=5)
    budget = _WalkBudget(policy)
    for index in range(20):
        entry = tmp_path / f"e{index}"
        entry.mkdir()
        for file_index in range(3):
            (entry / f"f{file_index}").write_bytes(b"x")

    scans = [_scan_entry(tmp_path / f"e{index}", policy, budget) for index in range(20)]

    assert sum(scan.nodes for scan in scans) <= policy.content_walk_max_nodes + 1
    # every entry after the budget ran out degrades to the directory clock
    assert all(scan.complete is False for scan in scans[1:])
    assert all(scan.newest_mtime is None for scan in scans[1:])


def test_scan_depth_cap_prunes_instead_of_descending(tmp_path):
    from hermes_cli.storage_retention import _WalkBudget, _scan_entry

    deep = tmp_path / "root" / "a" / "b" / "c"
    deep.mkdir(parents=True)
    (deep / "only.bin").write_bytes(b"x" * 100)

    policy = CachePolicy(content_walk_max_depth=2)
    scan = _scan_entry(tmp_path / "root", policy, _WalkBudget(policy))

    assert scan.size == 0  # dirs[:] = [] at the cap: "c" was never entered
    assert scan.newest_mtime is None
    assert scan.complete is False  # a pruned subtree is a partial scan


def test_depth_cap_retains_an_entry_with_a_fresh_file_below_the_cap(tmp_path):
    """RED on a74b02eb: the depth cap pruned the subtree but still reported
    ``complete=True``, so the content clock used the stale shallow file and the
    live entry was evicted.

    Spec §1.5(5)/§6.1: on a depth-cap hit ``newest_mtime=None`` and
    ``complete=False``; the entry falls back to the directory mtime (18 h here,
    inside the 3-day scratch window) and must be kept. ``size`` stays a lower
    bound because the deep file is never visited.
    """
    cache = tmp_path / "cache"
    entry = cache / "scratch" / "deep-live"
    entry.mkdir(parents=True)

    shallow = entry / "stale.bin"
    shallow.write_bytes(b"x" * 4096)
    _stamp(shallow, 100 * DAY)  # stale shallow content

    deep = entry
    for index in range(1, 18):  # entry-relative depth 17: below the cap
        deep = deep / f"d{index}"
    deep.mkdir(parents=True)
    fresh = deep / "fresh.bin"
    fresh.write_bytes(b"x" * 4096)
    _stamp(fresh, 60.0)  # written a minute ago: the entry is live

    _stamp(entry, 18 * 3600)  # last: the directory clock is the fail-safe one

    policy = CachePolicy(content_walk_max_depth=16)
    entries = cache_entries(cache, policy)
    scanned = entries[0]

    assert scanned.scan_complete is False
    assert scanned.newest_mtime is None
    assert scanned.size == 4096  # lower bound: only the shallow file was visited

    victims, before, after = select_cache_evictions(entries, policy, now=NOW)
    assert [v.path.name for v in victims] == []
    assert (before, after) == (4096, 4096)
    assert entry.is_dir()


def test_exhausted_walk_budget_degrades_to_the_directory_clock(tmp_path):
    cache = tmp_path / "cache"
    _probe_home(cache, "probe", files=1, bytes_each=8, content_age=100 * DAY, dir_age=18 * 3600)

    policy = CachePolicy(content_walk_budget_seconds=0.0)
    entries = cache_entries(cache, policy)
    scanned = entries[0]
    assert scanned.scan_complete is False
    assert scanned.newest_mtime is None

    victims, before, after = select_cache_evictions(entries, policy, now=NOW)
    assert victims == []  # degraded never means more aggressive than the legacy clock
    assert after == before


def test_policies_from_config_parses_the_content_clock_and_the_cap():
    cache_policy, _checkpoint = policies_from_config({"caches": {
        "clock": "CONTENT",           # anything but "dir" means the content clock
        "scratch_cap_mb": 512,
        "content_walk_max_depth": 8,
        "content_walk_max_nodes": 1_000,
        "content_walk_budget_seconds": 5,
    }})
    assert cache_policy.clock == "content"
    assert cache_policy.scratch_cap_bytes == 512 * 1024 * 1024
    assert cache_policy.content_walk_max_depth == 8
    assert cache_policy.content_walk_max_nodes == 1_000
    assert cache_policy.content_walk_budget_seconds == 5.0

    assert policies_from_config({"caches": {"clock": "dir"}})[0].clock == "dir"
    assert policies_from_config({"caches": {"clock": 7}})[0].clock == "content"
    defaults, _checkpoint = policies_from_config(None)
    assert defaults.clock == "content"
    assert defaults.scratch_cap_bytes == 1024 * 1024 * 1024
    assert (defaults.content_walk_max_depth, defaults.content_walk_max_nodes,
            defaults.content_walk_budget_seconds) == (16, 400_000, 60.0)


def test_cap_never_deletes_a_fresh_entry_the_age_rule_left_alone(tmp_path):
    """The cap sums SURVIVING scratch bytes only (review round 1, blocking 1).

    Three 100 B entries, cap 150 B, every directory 7 h old so the floor does
    not interfere. ``a``/``b`` are age-stale, so the age rule takes them; ``c``
    is fresh. The cap must then see only ``c`` (100 B <= 150 B) and stop. A loop
    that counted already-chosen victims in the sum keeps deleting and takes
    ``c`` too, leaving 0 B of survivors against a 150 B cap.
    """
    cache = tmp_path / "cache"
    for name, content_age in (("a-stale", 5 * DAY), ("b-stale", 4 * DAY),
                              ("c-fresh", 0.5 * DAY)):
        _probe_home(cache, name, files=1, bytes_each=100,
                    content_age=content_age, dir_age=7 * 3600)

    policy = CachePolicy(
        max_age_days=14, scratch_max_age_days=3, min_age_hours=6,
        max_bytes=0, scratch_cap_bytes=150,
    )
    entries = cache_entries(cache)
    victims, before, after = select_cache_evictions(entries, policy, now=NOW)

    assert [v.path.name for v in victims] == ["a-stale", "b-stale"]
    assert (before, after) == (300, 100)


def test_manifest_records_a_degraded_sweep(tmp_path):
    """A truncated walk is reported (manifest + report), never raised, never an error."""
    profile = tmp_path / "profiles" / "alpha"
    profile.mkdir(parents=True)
    (profile / "state.db").write_bytes(b"live")
    stale = _probe_home(
        profile / "cache", "probe", files=2, bytes_each=16,
        content_age=100 * DAY, dir_age=18 * 3600,
    )

    manifest = tmp_path / "manifest.txt"
    report = run_retention(
        tmp_path / "profiles",
        cache_policy=CachePolicy(content_walk_max_nodes=1),
        checkpoint_policy=CheckpointPolicy(max_age_days=0, max_bytes=0),
        dry_run=True,
        manifest_path=manifest,
        now=NOW,
    )

    text = manifest.read_text(encoding="utf-8")
    assert "# degraded: alpha: 1 entries fell back to the directory-mtime clock" in text
    assert report.degraded == ("alpha: 1 entries",)
    assert report.profiles[0].degraded_entries == 1
    assert report.errors == ()  # degraded is not an error: the cron exit code stays 0
    assert "degraded: 1 entries fell back" in format_report(report)
    assert stale.is_dir()  # dir clock: 18 h old, inside the 3-day window


def test_executor_apply_evicts_a_fresh_directory_with_stale_content(tmp_path):
    """End to end: the new clock evicts, and the directory-mtime TOCTOU guard still passes."""
    profile = tmp_path / "profiles" / "alpha"
    profile.mkdir(parents=True)
    (profile / "state.db").write_bytes(b"live")
    cache = profile / "cache"
    stale = _probe_home(
        cache, "probe-stale-content",
        content_age=100 * DAY, dir_age=18 * 3600,
    )
    # a COPY of the live database is not live: it ages out with the tree
    (stale / "state.db").write_bytes(b"copy")
    _stamp(stale / "state.db", 100 * DAY)

    manifest = tmp_path / "manifest.txt"
    report = run_retention(
        tmp_path / "profiles",
        cache_policy=CachePolicy(),
        checkpoint_policy=CheckpointPolicy(max_age_days=0, max_bytes=0),
        dry_run=False,
        manifest_path=manifest,
        now=NOW,
    )

    assert not stale.exists()
    assert report.errors == ()
    assert (profile / "state.db").read_bytes() == b"live"
    text = manifest.read_text(encoding="utf-8")
    assert "probe-stale-content" in text
    assert "older than 3 days" in text
    assert "scratch_cap_mb=1024" in text and "clock=content" in text

