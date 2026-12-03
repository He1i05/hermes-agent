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
    cache_entries,
    card_id_from_name,
    is_database_name,
    open_card_ids,
    policies_from_config,
    protected_reason,
    run_retention,
    select_cache_evictions,
    select_checkpoint_evictions,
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

    assert protected_reason(profile / "state.db", profile, live_card_ids=frozenset()) == "database"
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
    junk = profile / "cache" / "scratch" / "probe-junk"
    junk.mkdir(parents=True)
    (junk / "big.bin").write_bytes(b"x" * 2048)
    # a probe home carrying a copy of live state.db: the whole directory is excluded
    home = profile / "cache" / "scratch" / "probe-home.abcd"
    home.mkdir(parents=True)
    (home / "state.db").write_bytes(b"live")
    (home / "small.bin").write_bytes(b"s" * 10)
    (profile / "cache" / "web").mkdir()
    (profile / "cache" / "web" / "page.html").write_bytes(b"p" * 100)
    # deterministic age order: junk is the oldest eligible entry
    os.utime(junk, (NOW - 2 * DAY, NOW - 2 * DAY))
    os.utime(profile / "cache" / "web", (NOW - DAY, NOW - DAY))
    os.utime(home, (NOW - 3 * DAY, NOW - 3 * DAY))
    return profile


def _policy() -> tuple[CachePolicy, CheckpointPolicy]:
    return (
        CachePolicy(max_age_days=14, min_age_hours=0.0, max_bytes=1024),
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
    assert (profile / "cache" / "scratch" / "probe-junk" / "big.bin").exists()
    text = manifest.read_text(encoding="utf-8")
    assert "DRY RUN" in text
    # the probe home holds a state.db copy -> the whole tree is excluded, never planned
    assert "probe-home.abcd" not in text
    assert "state.db" not in text
    assert "probe-junk" in text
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
    assert not (profile / "cache" / "scratch" / "probe-junk" / "big.bin").exists()
    assert (profile / "cache" / "scratch" / "probe-home.abcd" / "state.db").exists()
    assert (profile / "cache" / "scratch" / "probe-home.abcd" / "small.bin").exists()
    assert "removed\tcache\talpha" in manifest.read_text(encoding="utf-8")

    second = run_retention(tmp_path / "profiles", **kwargs)
    assert second.cache_removed == 0
    assert second.removed_paths == 0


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
        "caches": {"max_age_days": 3, "min_age_hours": 1, "max_profile_mb": 10},
        "checkpoints": {"keep_last_projects": 2, "max_age_days": 4,
                        "min_keep_hours": 2, "max_profile_mb": 20},
    })
    assert cache_policy == CachePolicy(max_age_days=3.0, min_age_hours=1.0, max_bytes=10 * 1024 * 1024)
    assert checkpoint_policy == CheckpointPolicy(
        keep_last_projects=2, max_age_days=4.0, min_keep_hours=2.0, max_bytes=20 * 1024 * 1024,
    )
    defaults = policies_from_config(None)
    assert defaults[0].max_age_days == 14
    assert defaults[1].keep_last_projects == 5
