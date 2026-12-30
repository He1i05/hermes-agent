"""Behaviour contracts for bounded per-store session retention (Option C).

Regression for an unbounded ``state.db``: the user approved a 1,000 MB
per-store ceiling (card ``t_737c1743``) and the pruner landed in
``hermes_cli.session_store_retention``.  Every fixture here is a SYNTHESIZED
store built on the real persistence schema (``open_persistence``) inside a
temp home; a helper refuses the live root/profile store paths outright, so a
test can never point at ``~/.hermes`` state.  The literal 1,000 MB case needs
about 1 GB of real pages, writes them into a throwaway temp directory (tmpfs
when the host has one with room) and removes the directory in ``finally``.

Covered contract, one test each: under-ceiling no-op, the 14-day floor, the
four never-delete classes (pinned / open / archived / messaging), kanban.db
untouched, dry-run fidelity, idempotency, the kill switch, CLI dry-run
default, the root backup gate, and pruning above the literal 1,000 MB ceiling
until the store is under it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pytest

from hermes_cli.session_store_retention import (
    DEFAULT_MAX_STORE_BYTES,
    DEFAULT_MIN_AGE_DAYS,
    KILL_SWITCH_ENV,
    SessionStorePolicy,
    _profile_manifest_entry,
    discover_stores,
    plan_store,
    run_session_store_retention,
)
from persistence_assembly import open_persistence, profile_scope

DAY = 86400.0
MIB = 1024 * 1024
#: A fixed clock keeps every fixture's age arithmetic away from wall time.
NOW = 1_800_000_000.0

CLI_PATH = Path(__file__).resolve().parents[2] / "scripts" / "session_store_retention.py"


# ---------------------------------------------------------------------------
# Live-store guard: a fixture must never be the real thing
# ---------------------------------------------------------------------------

def _live_store_paths() -> tuple[Path, Path]:
    """The real root store path and the real profiles root — no filesystem access.

    The suite's ``home_io_guard`` refuses even a stat/glob under the real
    ``~/.hermes``, so this is pure string arithmetic (``Path.home()`` only
    expands ``~``).
    """
    root = Path(os.path.normpath(os.fspath(Path.home() / ".hermes")))
    return root / "state.db", root / "profiles"


def _refuse_live_store_path(db_path: Path) -> None:
    """Fail loudly instead of pointing a fixture at a live store.

    A temp copy may itself live under ``~/.hermes/profiles/<p>/cache/scratch``
    (the pytest temp root), so the check is exact: the root store, or any
    ``profiles/<name>/state.db`` path — never a substring of the path.
    """
    root_store, profiles_root = _live_store_paths()
    normalized = Path(os.path.normpath(os.fspath(db_path)))
    if normalized == root_store or (
        normalized.name == "state.db" and normalized.parent.parent == profiles_root
    ):
        raise AssertionError(
            f"refusing to use the live store {normalized}: copy it into a temp home first"
        )


# ---------------------------------------------------------------------------
# Fixture building on the real schema
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Seed:
    """One session to land; ``payload`` bytes ride in a tool-result message.

    ``ended_age_days`` defaults to ``age_days`` (ended == last activity, the
    common case).  Set it apart to model a session whose ``ended_at`` diverged
    from its activity — e.g. a reaper closing an idle old session today.
    """

    id: str
    age_days: float
    payload_bytes: int = MIB
    source: str = "tui"
    pinned: bool = False
    archived: bool = False
    open: bool = False
    role: str = "tool"
    end_reason: str = "done"
    ended_age_days: float | None = None


def _insert_session(conn: sqlite3.Connection, seed: Seed, *, now: float) -> None:
    ts = now - seed.age_days * DAY
    ended_ts = ts if seed.ended_age_days is None else now - seed.ended_age_days * DAY
    conn.execute(
        "INSERT INTO sessions (id, source, started_at, ended_at, end_reason,"
        " last_activity_at, pinned, archived, message_count)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)",
        (
            seed.id,
            seed.source,
            ts - 600.0,
            None if seed.open else ended_ts,
            None if seed.open else seed.end_reason,
            ts,
            int(seed.pinned),
            int(seed.archived),
        ),
    )
    if seed.payload_bytes > 0:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp,"
            " active, compacted) VALUES (?, ?, zeroblob(?), ?, 1, 0)",
            (seed.id, seed.role, seed.payload_bytes, ts),
        )


def _seed_store(db_path: Path, seeds: tuple[Seed, ...], *, now: float) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        with conn:
            for seed in seeds:
                _insert_session(conn, seed, now=now)
    finally:
        conn.close()


@pytest.fixture(scope="session")
def schema_template(tmp_path_factory) -> Path:
    """One real-schema ``state.db``, copied per test (creation is not cheap)."""
    home = tmp_path_factory.mktemp("retention-schema")
    with open_persistence(profile_scope(home=home), eager=True):
        pass
    db_path = home / "state.db"
    assert db_path.is_file(), "the real persistence schema fixture was not created"
    yield db_path
    shutil.rmtree(home, ignore_errors=True)


@pytest.fixture
def build_store(tmp_path, schema_template, request):
    """Build a temp store from the real schema; refuses anything outside the temp root."""

    def build(seeds, *, home=None, now: float = NOW) -> Path:
        target = Path(home) if home is not None else tmp_path / "home"
        target.mkdir(parents=True, exist_ok=True)
        db_path = target / "state.db"
        _refuse_live_store_path(db_path)
        assert db_path.resolve().is_relative_to(tmp_path.resolve()), (
            "fixture stores must be a temp copy under the test root"
        )
        # The ceiling planner's age floor is max(min_age_days, the store's own
        # sessions.retention_days); pin the store TTL to the suite's 14-day floor
        # so every fixture's 14-day expectation stays the contract.
        (target / "config.yaml").write_text("sessions:\n  retention_days: 14\n",
                                            encoding="utf-8")
        shutil.copy2(schema_template, db_path)
        _seed_store(db_path, tuple(seeds), now=now)
        # A completed run leaves no store copies behind, whatever pytest's
        # own tmp retention policy is.
        request.addfinalizer(lambda: shutil.rmtree(target, ignore_errors=True))
        return target

    return build


# ---------------------------------------------------------------------------
# Receipt / store assertions
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(MIB), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _session_ids(db_path: Path) -> set[str]:
    with closing(sqlite3.connect(db_path)) as conn:
        return {row[0] for row in conn.execute("SELECT id FROM sessions")}


def _store_row(receipt: dict, name: str = "default") -> dict:
    matches = [row for row in receipt["stores"] if row["store"] == name]
    assert len(matches) == 1, f"expected one {name!r} store row: {receipt['stores']}"
    return matches[0]


def _sidecars(db_path: Path) -> list[str]:
    prefix = db_path.name + "-"
    return sorted(p.name for p in db_path.parent.iterdir() if p.name.startswith(prefix))


def _effective_bytes(home: Path) -> int:
    """The store's live bytes, read through the pruner's own public planner."""
    plan = plan_store(
        discover_stores(home)[0],
        SessionStorePolicy(max_store_bytes=1 << 50, root_backup_require=False),
        now=NOW,
    )
    assert plan.status == "under_ceiling" and plan.sizes is not None
    return plan.sizes.effective_bytes


def _policy_over(home: Path, *, over_by: int, **overrides) -> SessionStorePolicy:
    """A policy whose ceiling sits ``over_by`` bytes below the store's live size."""
    values = dict(
        max_store_bytes=_effective_bytes(home) - over_by,
        headroom_bytes=0,
        min_age_days=DEFAULT_MIN_AGE_DAYS,
        root_backup_require=False,
    )
    values.update(overrides)
    return SessionStorePolicy(**values)


def _run(home: Path, policy: SessionStorePolicy, *, dry_run: bool,
         out: Path, tag: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    return run_session_store_retention(
        home,
        policy=policy,
        dry_run=dry_run,
        now=NOW,
        receipt_path=out / f"{tag}.json",
        manifest_path=out / f"{tag}.manifest.txt",
    )


def _load_cli():
    spec = importlib.util.spec_from_file_location("session_store_retention_cli", CLI_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Under / over the DEFAULT 1,000 MB ceiling
# ---------------------------------------------------------------------------

def test_store_below_the_default_ceiling_deletes_nothing(build_store, tmp_path):
    home = build_store([Seed("s-a", 60), Seed("s-b", 50), Seed("s-c", 40)])
    before = _sha256(home / "state.db")

    receipt = _run(home, SessionStorePolicy(root_backup_require=False),
                   dry_run=False, out=tmp_path / "out", tag="below")

    row = _store_row(receipt)
    assert row["status"] == "under_ceiling"
    assert row["ceiling"] == DEFAULT_MAX_STORE_BYTES == 1000 * MIB
    assert row["rows_selected"] == 0 and row["rows_deleted"] == 0
    assert receipt["fleet"]["over_ceiling"] == 0
    assert receipt["fleet"]["bytes_before"] == row["size_before"]
    assert receipt["fleet"]["rows_deleted"] == 0
    assert receipt["fleet"]["ceiling_bytes"] == 1000 * MIB
    assert _sha256(home / "state.db") == before
    assert _session_ids(home / "state.db") == {"s-a", "s-b", "s-c"}


def _roomy_fixture_root() -> Path:
    """A temp root that can take a ~1 GB file: tmpfs when it has room, else TMPDIR.

    The suite runner points TMPDIR at a disk-backed directory; a real 1 GB
    fixture there costs minutes on an SD card, so prefer a RAM-backed ``/tmp``
    when the host has one with room.  Every path here is a throwaway temp copy
    and the caller removes it in ``finally``.
    """
    for candidate in (Path("/tmp"), Path(tempfile.gettempdir())):
        try:
            stat = os.statvfs(candidate)
        except OSError:
            continue
        if candidate.is_dir() and stat.f_bavail * stat.f_frsize > 1536 * MIB:
            return Path(tempfile.mkdtemp(prefix="hermes-retention-", dir=candidate))
    return Path(tempfile.mkdtemp(prefix="hermes-retention-"))


def _build_literal_ceiling_store(home: Path, *, count: int = 1024) -> None:
    """``count`` one-MB sessions, ``s-0000`` oldest; live bytes just over 1,000 MB."""
    home.mkdir(parents=True, exist_ok=True)
    # The store TTL is the ceiling planner's age floor; pin it to 14 d for the
    # 30-day-old fixture sessions.
    (home / "config.yaml").write_text("sessions:\n  retention_days: 14\n", encoding="utf-8")
    with open_persistence(profile_scope(home=home), eager=True):
        pass
    conn = sqlite3.connect(home / "state.db")
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        with conn:
            for index in range(count):
                age = 30.0 - index * 0.01  # s-0000 = 30.0 d (oldest), all > 14 d
                ts = NOW - age * DAY
                conn.execute(
                    "INSERT INTO sessions (id, source, started_at, ended_at,"
                    " end_reason, last_activity_at, pinned, archived,"
                    " message_count)"
                    " VALUES (?, 'tui', ?, ?, 'done', ?, 0, 0, 1)",
                    (f"s-{index:04d}", ts - 600.0, ts, ts),
                )
                conn.execute(
                    "INSERT INTO messages (session_id, role, content, timestamp,"
                    " active, compacted) VALUES (?, 'tool', zeroblob(?), ?, 1, 0)",
                    (f"s-{index:04d}", MIB, ts),
                )
    finally:
        conn.close()


def test_store_above_one_gigabyte_prunes_oldest_until_under_the_ceiling():
    root = _roomy_fixture_root()
    home = root / "home"
    try:
        _build_literal_ceiling_store(home)
        policy = SessionStorePolicy(root_backup_require=False)

        dry = run_session_store_retention(
            home, policy=policy, dry_run=True, now=NOW,
            receipt_path=root / "dry.json", manifest_path=root / "dry.manifest.txt",
        )
        dry_row = _store_row(dry)
        assert dry_row["status"] == "dry_run"
        assert dry_row["ceiling"] == 1000 * MIB
        assert dry_row["effective_before"] > DEFAULT_MAX_STORE_BYTES
        assert dry_row["over_by"] > 0
        candidates = [c["session_id"] for c in dry_row["candidates"]]
        assert candidates == [f"s-{index:04d}" for index in range(len(candidates))]
        assert len(candidates) >= 1
        assert dry_row["rows_selected"] == len(candidates)
        assert dry_row["rows_deleted"] == 0
        assert dry_row["reclaimed_bytes_estimate"] > 0

        applied = run_session_store_retention(
            home, policy=policy, dry_run=False, now=NOW,
            receipt_path=root / "apply.json", manifest_path=root / "apply.manifest.txt",
        )
        row = _store_row(applied)
        assert row["status"] == "pruned"
        assert row["rows_deleted"] == row["rows_selected"] == len(candidates)
        assert [c["session_id"] for c in row["candidates"]] == candidates
        assert row["effective_after"] is not None
        assert row["effective_after"] <= DEFAULT_MAX_STORE_BYTES
        survivors = _session_ids(home / "state.db")
        assert survivors == {f"s-{index:04d}" for index in range(len(candidates), 1024)}

        after = run_session_store_retention(
            home, policy=policy, dry_run=True, now=NOW,
            receipt_path=root / "post.json", manifest_path=root / "post.manifest.txt",
        )
        post = _store_row(after)
        assert post["status"] == "under_ceiling"
        assert post["rows_selected"] == post["rows_deleted"] == 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# The 14-day floor
# ---------------------------------------------------------------------------

def test_sessions_that_ended_within_min_age_are_never_deleted(build_store, tmp_path):
    seeds = [
        Seed("s-oldest", 60),
        Seed("s-older", 50),
        Seed("s-13d", 13),
        Seed("s-10d", 10),
        Seed("s-1d", 1),
    ]
    home = build_store(seeds)
    policy = _policy_over(home, over_by=MIB // 2)

    dry = _run(home, policy, dry_run=True, out=tmp_path / "out", tag="young-dry")
    row = _store_row(dry)
    assert row["status"] == "dry_run"
    assert [c["session_id"] for c in row["candidates"]] == ["s-oldest"]
    assert row["skipped"]["too_young"] == 3
    assert row["rows_selected"] == 1 and row["rows_deleted"] == 0

    applied = _run(home, policy, dry_run=False, out=tmp_path / "out", tag="young")
    row = _store_row(applied)
    assert row["status"] == "pruned"
    assert [c["session_id"] for c in row["candidates"]] == ["s-oldest"]
    assert row["rows_deleted"] == 1
    assert row["skipped"]["too_young"] == 3
    assert _session_ids(home / "state.db") == {"s-older", "s-13d", "s-10d", "s-1d"}


def test_overshoot_covered_only_by_young_sessions_fails_open(build_store, tmp_path):
    home = build_store([Seed("s-13d", 13), Seed("s-10d", 10), Seed("s-1d", 1)])
    policy = _policy_over(home, over_by=MIB // 2)
    before = _sha256(home / "state.db")

    receipt = _run(home, policy, dry_run=False, out=tmp_path / "out", tag="young-only")

    row = _store_row(receipt)
    assert row["status"] == "insufficient_eligible"
    assert row["rows_selected"] == 0 and row["rows_deleted"] == 0
    assert row["skipped"]["too_young"] == 3
    assert _sha256(home / "state.db") == before


def test_ended_at_diverging_from_recency_cannot_smuggle_a_young_session_out(
    build_store, tmp_path
):
    """The 14-day floor is enforced by the delete, not only by the classifier.

    ``s-ended-yesterday`` is the most idle session (60 d) but it ended 1 day
    ago, so the classifier protects it.  A recency-only delete still takes it
    (the plan cutoff sits past its recency), which both deleted a protected
    session and produced ``selected=1 deleted=2`` with the victim missing from
    the manifest.
    """
    home = build_store([
        Seed("s-ended-yesterday", 60, ended_age_days=1),
        Seed("s-middle", 45),
        Seed("s-newest", 40),
    ])
    policy = _policy_over(home, over_by=MIB // 2)

    dry = _run(home, policy, dry_run=True, out=tmp_path / "out", tag="divergence-dry")
    row = _store_row(dry)
    assert row["status"] == "dry_run"
    manifest_ids = [c["session_id"] for c in row["candidates"]]
    assert "s-ended-yesterday" not in manifest_ids
    assert row["skipped"]["too_young"] == 1
    before = _session_ids(home / "state.db")
    assert _sha256(home / "state.db")  # the dry run wrote no rows

    applied = _run(home, policy, dry_run=False, out=tmp_path / "out", tag="divergence")
    row = _store_row(applied)

    after = _session_ids(home / "state.db")
    assert "s-ended-yesterday" in after, "a session ended 1 day ago was deleted"
    deleted = sorted(before - after)
    # The manifest is the deleted set: no row vanished that it did not name.
    assert [c["session_id"] for c in row["candidates"]] == manifest_ids
    assert deleted == sorted(manifest_ids)
    assert row["status"] == "pruned"
    assert row["rows_selected"] == row["rows_deleted"] == len(manifest_ids)
    assert row["rows_refused"] == 0
    assert list(row["refused_ids"]) == []
    assert list(row["unlisted_deleted_ids"]) == []
    assert sorted(row["deleted_ids"]) == deleted
    assert applied["fleet"]["rows_selected"] == applied["fleet"]["rows_deleted"]

    manifest = (tmp_path / "out" / "divergence.manifest.txt").read_text(encoding="utf-8")
    victim_lines = [line for line in manifest.splitlines()
                    if line and not line.startswith("#")]
    assert sorted(line.split("\t")[3] for line in victim_lines) == sorted(manifest_ids)
    assert "s-ended-yesterday" not in manifest
    assert "# executed:" in manifest


def test_a_single_eligible_session_still_covers_the_overshoot(build_store, tmp_path):
    """probe(k) covers the first k rows: the old strict-< cutoff covered k-1.

    A store whose only eligible row is exactly what the overshoot needs used to
    fail open to ``insufficient_eligible`` and delete nothing.
    """
    home = build_store([
        Seed("s-only-eligible", 60, payload_bytes=2 * MIB),
        Seed("s-young-a", 10),
        Seed("s-young-b", 1),
    ])
    policy = _policy_over(home, over_by=MIB // 2)

    dry = _run(home, policy, dry_run=True, out=tmp_path / "out", tag="single-dry")
    row = _store_row(dry)
    assert row["status"] == "dry_run"
    assert [c["session_id"] for c in row["candidates"]] == ["s-only-eligible"]

    applied = _run(home, policy, dry_run=False, out=tmp_path / "out", tag="single")
    row = _store_row(applied)
    assert row["status"] == "pruned"
    assert row["rows_selected"] == row["rows_deleted"] == 1
    assert _session_ids(home / "state.db") == {"s-young-a", "s-young-b"}


# ---------------------------------------------------------------------------
# pinned / open / archived / messaging: never deleted, however old
# ---------------------------------------------------------------------------

PROTECTED = (
    Seed("s-pinned", 90, pinned=True),
    Seed("s-open", 85, open=True),
    Seed("s-archived", 80, archived=True),
    Seed("s-telegram", 75, source="telegram"),
    Seed("s-discord", 70, source="discord"),
)
ELIGIBLE_OLD = (
    Seed("s-oldest", 60, payload_bytes=2 * MIB),
    Seed("s-second", 50, payload_bytes=2 * MIB),
    Seed("s-third", 40, payload_bytes=2 * MIB),
)


def test_pinned_open_archived_and_messaging_rows_survive_apply(build_store, tmp_path):
    home = build_store(PROTECTED + ELIGIBLE_OLD + (Seed("s-young", 13),))
    policy = _policy_over(home, over_by=2 * MIB + MIB // 2)

    dry = _run(home, policy, dry_run=True, out=tmp_path / "out", tag="protected-dry")
    row = _store_row(dry)
    candidates = [c["session_id"] for c in row["candidates"]]
    assert candidates == ["s-oldest", "s-second"]
    assert row["skipped"] == {
        "active": 1,
        "no_activity": 0,
        "too_young": 1,
        "pinned": 1,
        "archived": 1,
        "messaging": 2,
    }

    applied = _run(home, policy, dry_run=False, out=tmp_path / "out", tag="protected")
    row = _store_row(applied)
    assert row["status"] == "pruned"
    assert row["rows_deleted"] == row["rows_selected"] == len(candidates)
    assert [c["session_id"] for c in row["candidates"]] == candidates
    assert _session_ids(home / "state.db") == (
        {seed.id for seed in PROTECTED} | {"s-third", "s-young"}
    )


# ---------------------------------------------------------------------------
# kanban.db in the same directory
# ---------------------------------------------------------------------------

def _write_kanban(path: Path) -> None:
    conn = sqlite3.connect(path)
    try:
        with conn:
            conn.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, status TEXT)")
            conn.executemany(
                "INSERT INTO tasks VALUES (?, ?)",
                [("t_one", "done"), ("t_two", "running")],
            )
    finally:
        conn.close()


def test_kanban_db_is_never_opened_or_touched(build_store, tmp_path):
    home = build_store([Seed(f"s-{index}", 60 - index) for index in range(4)])
    kanban = home / "kanban.db"
    _write_kanban(kanban)
    before = (kanban.stat().st_size, kanban.stat().st_mtime_ns, _sha256(kanban))

    receipt = _run(home, _policy_over(home, over_by=MIB),
                   dry_run=False, out=tmp_path / "out", tag="kanban")

    row = _store_row(receipt)
    assert row["status"] == "pruned" and row["rows_deleted"] > 0
    after = (kanban.stat().st_size, kanban.stat().st_mtime_ns, _sha256(kanban))
    assert after == before
    assert _sidecars(kanban) == []
    assert [Path(entry["path"]).name for entry in receipt["stores"]] == ["state.db"]


@pytest.mark.platforms("posix")
def test_a_symlinked_store_file_is_refused(build_store, tmp_path):
    """"kanban.db is never opened" is structural: a symlink is not a store."""
    home = build_store([Seed(f"s-{index}", 60 - index) for index in range(4)])
    kanban = home / "kanban.db"
    _write_kanban(kanban)
    ghost = home / "profiles" / "ghost"
    ghost.mkdir(parents=True)
    (ghost / "state.db").symlink_to(kanban)
    before = (_sha256(kanban), _sidecars(kanban))

    assert [target.name for target in discover_stores(home)] == ["default"]

    # A caller that builds the target by hand is refused too, whatever the name.
    from hermes_cli.session_store_retention import StoreTarget

    plan = plan_store(StoreTarget(name="ghost", home=ghost, db_path=ghost / "state.db"),
                      _policy_over(home, over_by=MIB), now=NOW)
    assert plan.status == "refused_symlink"
    assert (_sha256(kanban), _sidecars(kanban)) == before


# ---------------------------------------------------------------------------
# dry-run: no rows changed, candidates and reclaimed bytes still reported
# ---------------------------------------------------------------------------

def test_dry_run_lists_candidates_and_reclaimed_bytes_without_writing(
    build_store, tmp_path
):
    home = build_store([Seed(f"s-{index}", 60 - index) for index in range(6)])
    policy = _policy_over(home, over_by=2 * MIB)
    before = _sha256(home / "state.db")

    receipt = _run(home, policy, dry_run=True, out=tmp_path / "out", tag="dry")

    row = _store_row(receipt)
    assert receipt["dry_run"] is True
    assert row["status"] == "dry_run"
    candidates = [c["session_id"] for c in row["candidates"]]
    assert candidates == [f"s-{index}" for index in range(len(candidates))]
    assert len(candidates) >= 2
    assert row["rows_selected"] == len(candidates)
    assert row["rows_deleted"] == 0
    assert row["reclaimed_bytes_estimate"] > 0
    assert receipt["fleet"]["reclaimed_bytes"] == row["reclaimed_bytes_estimate"]
    assert receipt["fleet"]["rows_deleted"] == 0
    for candidate in row["candidates"]:
        assert set(candidate) >= {
            "session_id", "last_active", "source", "messages", "payload_bytes"
        }
        assert candidate["payload_bytes"] == MIB
        assert candidate["messages"] == 1

    assert _sha256(home / "state.db") == before
    assert _sidecars(home / "state.db") == []
    manifest = (tmp_path / "out" / "dry.manifest.txt").read_text(encoding="utf-8")
    assert "DRY RUN" in manifest
    assert all(session_id in manifest for session_id in candidates)

    applied = _run(home, policy, dry_run=False, out=tmp_path / "out", tag="applied")
    row = _store_row(applied)
    assert row["status"] == "pruned"
    assert [c["session_id"] for c in row["candidates"]] == candidates
    assert row["rows_deleted"] == len(candidates)


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------

def test_second_run_on_the_pruned_store_is_a_no_op(build_store, tmp_path):
    home = build_store([Seed(f"s-{index}", 60 - index) for index in range(5)])
    policy = _policy_over(home, over_by=2 * MIB)

    first = _run(home, policy, dry_run=False, out=tmp_path / "out", tag="first")
    row = _store_row(first)
    assert row["status"] == "pruned" and row["rows_deleted"] > 0
    surviving = _session_ids(home / "state.db")

    second = _run(home, policy, dry_run=False, out=tmp_path / "out", tag="second")
    row = _store_row(second)
    assert row["status"] == "under_ceiling"
    assert row["rows_selected"] == 0 and row["rows_deleted"] == 0
    assert second["fleet"]["rows_deleted"] == 0
    # The receipt's "over ceiling" count must use the same live-byte measure as
    # the decision: the file is still larger than the ceiling after the prune.
    assert row["size_before"] > row["ceiling"]
    assert row["effective_before"] <= row["ceiling"]
    assert second["fleet"]["over_ceiling"] == 0
    assert _session_ids(home / "state.db") == surviving


# ---------------------------------------------------------------------------
# Kill switch
# ---------------------------------------------------------------------------

def test_kill_switch_skips_every_store_without_opening_it(
    build_store, tmp_path, monkeypatch
):
    hermes = tmp_path / "hermes"
    root_home = build_store(
        [Seed(f"s-{index}", 60 - index) for index in range(3)], home=hermes
    )
    profile_home = build_store(
        [Seed(f"p-{index}", 60 - index) for index in range(3)],
        home=hermes / "profiles" / "builder",
    )
    policy = SessionStorePolicy(
        max_store_bytes=MIB, headroom_bytes=0, root_backup_require=False
    )
    before = {home: _sha256(home / "state.db") for home in (root_home, profile_home)}
    monkeypatch.setenv(KILL_SWITCH_ENV, "1")

    receipt = _run(hermes, policy, dry_run=False, out=tmp_path / "out", tag="kill")

    assert receipt["kill_switch"] is True
    assert receipt["manifest_path"] is None
    assert {row["store"] for row in receipt["stores"]} == {"default", "builder"}
    for row in receipt["stores"]:
        assert row["status"] == "skipped_kill_switch"
        assert row["rows_considered"] == row["rows_selected"] == 0
        assert row["rows_deleted"] == 0
    assert receipt["fleet"]["rows_deleted"] == 0
    assert all(_sha256(home / "state.db") == digest for home, digest in before.items())

    # The CLI exits non-zero and deletes nothing too.
    rc = _load_cli().main([
        "--hermes-home", str(hermes), "--apply", "--force", "--json",
        "--receipt", str(tmp_path / "out" / "kill-cli.json"),
        "--manifest", str(tmp_path / "out" / "kill-cli.manifest.txt"),
    ])
    assert rc == 3
    payload = json.loads((tmp_path / "out" / "kill-cli.json").read_text())
    assert payload["kill_switch"] is True
    assert payload["fleet"]["rows_deleted"] == 0
    assert all(_sha256(home / "state.db") == digest for home, digest in before.items())


# ---------------------------------------------------------------------------
# CLI: dry-run is the default
# ---------------------------------------------------------------------------

def test_cli_defaults_to_dry_run_and_emits_the_receipt_json(
    build_store, tmp_path, capsys, monkeypatch
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "cli-home"))
    (tmp_path / "cli-home").mkdir()
    home = build_store([Seed(f"s-{index}", 60 - index) for index in range(6)])
    before = _sha256(home / "state.db")

    rc = _load_cli().main([
        "--hermes-home", str(home), "--max-store-mb", "5", "--headroom-mb", "0",
        "--root-backup-gate", "skip", "--json",
        "--receipt", str(tmp_path / "out" / "cli.json"),
        "--manifest", str(tmp_path / "out" / "cli.manifest.txt"),
    ])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    row = _store_row(payload)
    assert row["status"] == "dry_run"
    assert row["ceiling"] == 5 * MIB
    assert row["rows_deleted"] == 0
    assert row["rows_selected"] > 0
    assert payload["fleet"]["rows_deleted"] == 0
    assert _sha256(home / "state.db") == before


def test_cli_apply_refuses_when_the_policy_is_not_enabled(
    build_store, tmp_path, monkeypatch
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "cli-home"))
    (tmp_path / "cli-home").mkdir()
    home = build_store([Seed(f"s-{index}", 60 - index) for index in range(6)])
    before = _sha256(home / "state.db")
    receipt_path = tmp_path / "out" / "refused.json"

    rc = _load_cli().main([
        "--hermes-home", str(home), "--apply", "--receipt", str(receipt_path),
    ])

    assert rc == 3
    assert not receipt_path.exists()
    assert _sha256(home / "state.db") == before


def test_cli_refuses_a_config_whose_store_caps_exceed_the_fleet_ceiling(
    build_store, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "cli-home"))
    cli_home = tmp_path / "cli-home"
    cli_home.mkdir()
    (cli_home / "config.yaml").write_text(
        "retention:\n"
        "  sessions:\n"
        "    max_store_mb: 1000\n"
        "    store_overrides:\n"
        "      default: {max_store_mb: 1500}\n"
        "      builder: {max_store_mb: 2400}\n"
        "      scout: {max_store_mb: 2100}\n"
        "      wiki-keeper: {max_store_mb: 500}\n"
        "      reviewer: {max_store_mb: 250}\n"
        "      acer-worker: {max_store_mb: 30}\n",
        encoding="utf-8",
    )
    home = build_store([Seed("s-a", 60)])
    before = _sha256(home / "state.db")
    receipt_path = tmp_path / "out" / "capped.json"

    rc = _load_cli().main(["--hermes-home", str(home), "--json", "--receipt", str(receipt_path)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "6780" in err and "6000" in err
    assert not receipt_path.exists()
    assert _sha256(home / "state.db") == before


# ---------------------------------------------------------------------------
# Root backup gate
# ---------------------------------------------------------------------------

def test_root_store_apply_needs_a_fresh_integrity_proven_backup(
    build_store, tmp_path
):
    home = build_store(
        [Seed(f"s-{index}", 60 - index, payload_bytes=2 * MIB) for index in range(4)]
    )
    backups = tmp_path / "backups"
    backups.mkdir()
    policy = SessionStorePolicy(
        max_store_bytes=_effective_bytes(home) - MIB,
        headroom_bytes=0,
        root_backup_require=True,
        root_backup_paths=(str(backups),),
        root_backup_verify_integrity=True,
    )
    before = _sha256(home / "state.db")

    blocked = _run(home, policy, dry_run=False, out=tmp_path / "out", tag="gate-blocked")
    row = _store_row(blocked)
    assert row["status"] == "skipped_backup_gate"
    assert row["backup_gate"]["checked"] is True
    assert row["backup_gate"]["ok"] is False
    assert row["rows_deleted"] == 0
    assert _sha256(home / "state.db") == before

    # A fresh, integrity-checkable copy of the store satisfies the gate.  The
    # fixture clock (NOW) is a fixed epoch, so stamp the copy with it rather
    # than wall-clock time: the gate measures age against the run's `now`.
    shutil.copy2(home / "state.db", backups / "state.db")
    os.utime(backups / "state.db", (NOW, NOW))
    allowed = _run(home, policy, dry_run=False, out=tmp_path / "out", tag="gate-allowed")
    row = _store_row(allowed)
    assert row["status"] == "pruned", row["backup_gate"]
    assert row["backup_gate"]["ok"] is True
    assert row["backup_gate"]["integrity"] == "ok"
    assert row["rows_deleted"] > 0


# ---------------------------------------------------------------------------
# The guard itself
# ---------------------------------------------------------------------------

def test_fixture_helpers_refuse_live_store_paths():
    with pytest.raises(AssertionError, match="live store"):
        _refuse_live_store_path(Path.home() / ".hermes" / "state.db")
    with pytest.raises(AssertionError, match="live store"):
        _refuse_live_store_path(
            Path.home() / ".hermes" / "profiles" / "builder" / "state.db"
        )


def test_profile_manifest_entry_accepts_bom(tmp_path):
    """A BOM-prefixed PROFILE-STORES.json still resolves its store entry."""
    root = tmp_path / "snapshot"
    (root / "profiles").mkdir(parents=True)
    entry = {"carried_at_epoch": NOW}
    (root / "PROFILE-STORES.json").write_bytes(
        b"\xef\xbb\xbf" + json.dumps({"stores": {"default": entry}}).encode("utf-8")
    )
    assert _profile_manifest_entry(root / "profiles" / "state.db", "default") == entry
