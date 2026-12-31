"""Bounded per-store session retention for Hermes ``state.db`` stores (Option C).

A long-lived multi-profile install accumulates session transcripts in
``~/.hermes/state.db`` and ``~/.hermes/profiles/<name>/state.db`` with nothing to
bound them (measured: 3.73 GB across four stores, +77 MB/day fleet-wide).  This
module is the single owner of the **per-store byte ceiling** policy the user
approved on 2026-12-07 (card ``t_737c1743``; exact SQL and reclaim arithmetic in
``attachments/t_34794345/RETENTION-OPTIONS.md`` §5):

* A store is pruned **only** while its ``state.db`` exceeds ``max_store_bytes``
  (default 1,000 MB).  Under the ceiling it loses nothing.  The comparison is on
  **live** bytes (the file minus SQLite's reusable freelist pages): a prune
  frees pages but does not shrink the file, so this is what keeps a second run
  a no-op until real growth refills the freed space.
* Victims are **ended** sessions, evicted **oldest first**, and only while the
  estimated reclaim still covers the overshoot plus a small headroom band.  A
  session is eligible only when it ended at least ``min_age_days`` (14) ago and
  its freshest activity is that old too; the delete passes the same cutoffs to
  the persistence prune verb as ``last_active_before`` + ``ended_before``, so
  the rule holds where rows are actually removed, not only in the planner that
  writes the manifest.
* Never deleted: pinned sessions (and the continuations a pin covers), open /
  active sessions, archived sessions, and messaging sessions
  (``discord``/``telegram``/``slack``/``whatsapp``/``signal``).  These are
  structural in the selection *and* in the delete verb; they are not knobs.
* ``kanban.db`` and every non-``state.db`` file are never opened by this module;
  the only database it opens for a write is the store it is pruning.
* Fail-open: when the old, ended sessions cannot cover the overshoot the run
  deletes nothing and reports the store as still over ceiling (no data loss, no
  exception).

Execution shape (the same the sibling ``storage_retention`` module uses):
frozen policy → pure selection → **manifest written before the first mutation**
→ apply through the persistence layer's ``prune_sessions`` verb → structured
receipt.  ``--dry-run`` is the default and performs no database write at all.

Rollback, pre-registered (the card requires this in code *and* docs):

* **Backup that satisfies the gate** — for the root store
  (``~/.hermes/state.db``) a live run first looks for the newest ``state.db``
  under ``retention.sessions.root_backup_paths`` (default
  ``/mnt/mainpc/hermes-backup`` and ``~/.hermes/backups``) that is younger than
  ``root_backup_max_age_hours`` (36) and, when
  ``root_backup_verify_integrity`` is true, answers ``PRAGMA integrity_check`` =
  ``ok``.  No such file → the root store is skipped with a recorded reason and
  the other stores continue.  Profile stores are covered by the Layer-2
  snapshot named in the proposal (§3).
* **Restore command** — the operator-run runbook is
  ``attachments/t_63c50d14/restore-runbook-2026-12-06-snapshot.md`` (steps
  0–8).  Condensed: stop ``hermes-gateway`` + ``hermes-dashboard``
  (``systemctl --user stop ...``, prove with ``fuser -v``), move
  ``state.db``/``-wal``/``-shm`` aside (never delete), copy the gated backup
  into place, ``chown juozas:juozas`` + ``chmod 600``, ``PRAGMA
  integrity_check`` on the restored file, restart, confirm the session count.
* **Kill switch** — set ``HERMES_RETENTION_SESSIONS_DISABLED=1`` in the
  service/cron environment: every run (including ``--apply``) short-circuits
  before opening a store and records ``skipped_kill_switch``.  The config key
  ``retention.sessions.enabled: false`` is the second, durable switch; the
  scheduled entry defaults to dry-run.

Receipt (``retention.sessions`` section in ``config.yaml``; every field also
has a CLI flag on ``scripts/session_store_retention.py``)::

    {
      "tool": "session-store-retention", "version": 1,
      "started_at": "...", "finished_at": "...", "dry_run": true,
      "kill_switch": false, "policy": {...},
      "fleet": {"stores": 4, "over_ceiling": 2, "bytes_before": ...,
                "bytes_after": ..., "ceiling_bytes": ..., "reclaimed_bytes": ...},
      "stores": [{
        "store": "builder", "path": ".../profiles/builder/state.db",
        "status": "dry_run", "size_before": 1345564672, "size_after": null,
        "ceiling": 1048576000, "over_by": 296988672, "factor": 1.401,
        "rows_considered": 1084, "rows_eligible": 812, "rows_selected": 240,
        "rows_deleted": 0,
        "skipped": {"active": 3, "too_young": 52, "pinned": 0,
                    "archived": 4, "messaging": 0},
        "reclaimed_bytes_estimate": 296988672,
        "reclaimed_bytes_measured": 0,
        "backup_gate": {"checked": false, "reason": "dry_run"},
        "candidates": [{"session_id": "...", "last_active": 1759...,
                        "source": "kanban", "payload_bytes": 1234}],
        "detail": ""
      }]
    }
"""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

MIB = 1024 * 1024
DEFAULT_MAX_STORE_BYTES = 1000 * MIB
DEFAULT_MIN_AGE_DAYS = 14.0
DEFAULT_HEADROOM_BYTES = 8 * MIB
DEFAULT_KEEP_SOURCES = ("discord", "telegram", "slack", "whatsapp", "signal")
DEFAULT_ROOT_BACKUP_PATHS = ("/mnt/mainpc/hermes-backup", "~/.hermes/backups")
DEFAULT_ROOT_BACKUP_MAX_AGE_HOURS = 36.0
#: The ceiling planner's age floor is the LARGER of ``min_age_days`` and the
#: store's own ``sessions.retention_days`` (90 when the key is absent), so a
#: backstop can never evict a session younger than the TTL pass would.
DEFAULT_STORE_RETENTION_DAYS = 90.0
DEFAULT_MAX_VICTIMS_PER_STORE = 500
DEFAULT_PROFILE_BACKUP_PATHS = ("/mnt/mainpc/hermes-backup",)
DEFAULT_PROFILE_BACKUP_MAX_AGE_HOURS = 96.0
DEFAULT_PROFILE_BACKUP_VERIFY = "attested_quick_check"
_PROFILE_BACKUP_STATUSES = frozenset({"carried", "hardlink-unchanged", "carried-forward"})
_PROFILE_MANIFEST_NAME = "PROFILE-STORES.json"
KILL_SWITCH_ENV = "HERMES_RETENTION_SESSIONS_DISABLED"
_TOOL_NAME = "session-store-retention"
_RECEIPT_VERSION = 1
_TRUTHY = frozenset({"1", "true", "yes", "on"})
#: The store's ``coerce_epoch`` acceptance window; recency cells outside it are
#: ignored (mirrors ``persistence.sqlite.conversation._store.rules``).
_EPOCH_MIN = 0.0
_EPOCH_MAX = 4_200_000_000.0
#: Freshest of ``last_activity_at``, the latest message timestamp and
#: ``started_at`` — the engine's ``_LAST_ACTIVE_SQL`` with alias ``s``.  A
#: session with no trusted recency cell yields NULL and is never deletable.
_RECENCY_SQL = (
    "COALESCE("
    "(SELECT MAX(_rec.v) FROM ("
    "SELECT s.last_activity_at AS v"
    " UNION ALL "
    "SELECT (SELECT MAX(_rec_m.timestamp) FROM messages _rec_m"
    " WHERE _rec_m.session_id = s.id"
    f" AND _rec_m.timestamp BETWEEN {_EPOCH_MIN!r} AND {_EPOCH_MAX!r})"
    f") _rec WHERE _rec.v BETWEEN {_EPOCH_MIN!r} AND {_EPOCH_MAX!r}),"
    "(SELECT _rec_s.v FROM (SELECT s.started_at AS v) _rec_s"
    f" WHERE _rec_s.v BETWEEN {_EPOCH_MIN!r} AND {_EPOCH_MAX!r}))"
)
#: Upper bound for a dbstat-derived text→file factor; a drift past this is a
#: schema surprise, not a ratio to act on.
_MAX_FACTOR = 8.0


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StoreOverride:
    """Per-store backstop override (``retention.sessions.store_overrides.<store>``)."""

    max_store_mb: int | None = None
    max_sessions: int | None = None
    max_messages: int | None = None


@dataclass(frozen=True)
class StoreBackupGatePolicy:
    """Per-store backup precondition (``retention.sessions.store_backup_gate``)."""

    enabled: bool = True
    profile_backup_paths: tuple[str, ...] = DEFAULT_PROFILE_BACKUP_PATHS
    profile_backup_max_age_hours: float = DEFAULT_PROFILE_BACKUP_MAX_AGE_HOURS
    profile_backup_verify: str = DEFAULT_PROFILE_BACKUP_VERIFY


@dataclass(frozen=True)
class StoreLimits:
    """The resolved backstops and age floor for ONE store."""

    max_store_bytes: int
    max_sessions: int | None
    max_messages: int | None
    min_age_days: float
    store_retention_days: float
    max_victims: int


@dataclass(frozen=True)
class SessionStorePolicy:
    """Knobs for the per-store session ceiling (``retention.sessions``)."""

    max_store_bytes: int = DEFAULT_MAX_STORE_BYTES
    min_age_days: float = DEFAULT_MIN_AGE_DAYS
    headroom_bytes: int = DEFAULT_HEADROOM_BYTES
    keep_sources: tuple[str, ...] = DEFAULT_KEEP_SOURCES
    root_backup_require: bool = True
    root_backup_max_age_hours: float = DEFAULT_ROOT_BACKUP_MAX_AGE_HOURS
    root_backup_paths: tuple[str, ...] = DEFAULT_ROOT_BACKUP_PATHS
    root_backup_verify_integrity: bool = True
    max_sessions: int | None = None
    max_messages: int | None = None
    max_victims_per_store: int = DEFAULT_MAX_VICTIMS_PER_STORE
    store_overrides: Mapping[str, StoreOverride] = field(default_factory=dict)
    store_backup_gate: StoreBackupGatePolicy = field(default_factory=StoreBackupGatePolicy)


def _as_int(value: object, default: int) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _as_float(value: object, default: float) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _as_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    return default


def _as_sources(value: object, default: tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",")]
    if not isinstance(value, (list, tuple)):
        return default
    return tuple(str(item).strip().lower() for item in value if str(item).strip())


def policy_from_config(section: Mapping[str, object] | None) -> SessionStorePolicy:
    """Build the policy from the ``retention.sessions`` config section.

    Anything missing or odd falls back to the approved defaults; ``enabled`` is
    deliberately not part of this dataclass (the scheduler owns it), so this
    function never reads it. Raises :class:`ValueError` when the per-store
    ceilings exceed the fleet ceiling (see :func:`fleet_cap_violation`).
    """
    section = section if isinstance(section, Mapping) else {}
    if (violation := fleet_cap_violation(section)) is not None:
        raise ValueError(violation)
    max_mb = _as_int(section.get("max_store_mb"), DEFAULT_MAX_STORE_BYTES // MIB)
    headroom_mb = _as_int(section.get("headroom_mb"), DEFAULT_HEADROOM_BYTES // MIB)
    return SessionStorePolicy(
        max_store_bytes=max(1, max_mb) * MIB,
        min_age_days=max(0.0, _as_float(section.get("min_age_days"), DEFAULT_MIN_AGE_DAYS)),
        headroom_bytes=max(0, headroom_mb) * MIB,
        keep_sources=_as_sources(section.get("keep_sources"), DEFAULT_KEEP_SOURCES),
        root_backup_require=_as_bool(section.get("root_backup_require"), True),
        root_backup_max_age_hours=max(
            0.0, _as_float(section.get("root_backup_max_age_hours"), DEFAULT_ROOT_BACKUP_MAX_AGE_HOURS)
        ),
        root_backup_paths=_as_backup_paths(section.get("root_backup_paths")),
        root_backup_verify_integrity=_as_bool(section.get("root_backup_verify_integrity"), True),
        max_sessions=_as_optional_int(section.get("max_sessions")),
        max_messages=_as_optional_int(section.get("max_messages")),
        max_victims_per_store=max(
            1, _as_int(section.get("max_victims_per_store"), DEFAULT_MAX_VICTIMS_PER_STORE)
        ),
        store_overrides=_as_store_overrides(section.get("store_overrides")),
        store_backup_gate=_as_store_backup_gate(section.get("store_backup_gate")),
    )


def _as_optional_int(value: object) -> int | None:
    """A positive int or None (unset / bool / junk = no cap)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return max(1, number)


def _as_store_overrides(value: object) -> Mapping[str, StoreOverride]:
    if not isinstance(value, Mapping):
        return {}
    overrides: dict[str, StoreOverride] = {}
    for raw_name, raw_spec in value.items():
        name = str(raw_name).strip()
        if not name or not isinstance(raw_spec, Mapping):
            continue
        overrides[name] = StoreOverride(
            max_store_mb=_as_optional_int(raw_spec.get("max_store_mb")),
            max_sessions=_as_optional_int(raw_spec.get("max_sessions")),
            max_messages=_as_optional_int(raw_spec.get("max_messages")),
        )
    return overrides


def _fleet_cap_terms(section: Mapping[str, object] | None) -> tuple[int, int, int, int]:
    """``(cap_sum_mb, ceiling_mb, base_mb, override_count)`` for ``retention.sessions``."""
    section = section if isinstance(section, Mapping) else {}
    base_mb = max(1, _as_int(section.get("max_store_mb"), DEFAULT_MAX_STORE_BYTES // MIB))
    overrides = _as_store_overrides(section.get("store_overrides"))
    caps = [override.max_store_mb if override.max_store_mb is not None else base_mb
            for override in overrides.values()]
    return sum(caps), base_mb * len(overrides), base_mb, len(overrides)


def fleet_cap_sum_mb(section: Mapping[str, object] | None) -> tuple[int, int]:
    """Return ``(cap_sum_mb, ceiling_mb)`` for the ``retention.sessions`` section.

    Each configured ``store_overrides.<store>`` ceiling counts at its ``max_store_mb``
    (or the global ``max_store_mb`` when the override omits it); the fleet ceiling is
    the same global ceiling times the number of configured stores. Overrides therefore
    redistribute the fleet budget instead of raising its total: for any fleet the
    sum of resolved caps stays within ``max_store_mb x stores`` iff the overrides stay
    within ``max_store_mb x number of overrides``.
    """
    cap_sum_mb, ceiling_mb, _base_mb, _override_count = _fleet_cap_terms(section)
    return cap_sum_mb, ceiling_mb


def fleet_cap_violation(section: Mapping[str, object] | None) -> str | None:
    """Error text when the per-store ceilings exceed the fleet ceiling, else ``None``."""
    cap_sum_mb, ceiling_mb, base_mb, store_count = _fleet_cap_terms(section)
    if cap_sum_mb <= ceiling_mb:
        return None
    return (
        f"retention.sessions store_overrides caps sum to {cap_sum_mb} MiB, exceeding the "
        f"{ceiling_mb} MiB fleet ceiling (max_store_mb {base_mb} MiB x {store_count} stores)"
    )


def _as_profile_backup_paths(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return DEFAULT_PROFILE_BACKUP_PATHS
    paths = tuple(str(item).strip() for item in value if str(item).strip())
    return paths or DEFAULT_PROFILE_BACKUP_PATHS


def _as_store_backup_gate(value: object) -> StoreBackupGatePolicy:
    section = value if isinstance(value, Mapping) else {}
    return StoreBackupGatePolicy(
        enabled=_as_bool(section.get("enabled"), True),
        profile_backup_paths=_as_profile_backup_paths(section.get("profile_backup_paths")),
        profile_backup_max_age_hours=max(
            0.0,
            _as_float(section.get("profile_backup_max_age_hours"),
                      DEFAULT_PROFILE_BACKUP_MAX_AGE_HOURS),
        ),
        profile_backup_verify=str(
            section.get("profile_backup_verify") or DEFAULT_PROFILE_BACKUP_VERIFY
        ).strip().lower(),
    )


def _as_backup_paths(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return DEFAULT_ROOT_BACKUP_PATHS
    paths = tuple(str(item).strip() for item in value if str(item).strip())
    return paths or DEFAULT_ROOT_BACKUP_PATHS


def kill_switch_active(environ: Mapping[str, str] | None = None) -> bool:
    """True when ``HERMES_RETENTION_SESSIONS_DISABLED`` disables every prune."""
    env = os.environ if environ is None else environ
    return str(env.get(KILL_SWITCH_ENV, "")).strip().lower() in _TRUTHY


# ---------------------------------------------------------------------------
# Store discovery and read-only measurement
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StoreTarget:
    """One ``state.db`` store: the root (``default``) store or a profile's."""

    name: str
    home: Path
    db_path: Path
    is_root: bool = False


def _is_store_file(db_path: Path) -> bool:
    """A real ``state.db`` file — a symlinked store is refused.

    Without this, ``discover_stores`` follows a ``profiles/<name>/state.db``
    symlink and a "live prune" can open and delete inside a different database
    (e.g. ``kanban.db``), which makes the ``kanban.db``-is-never-opened
    guarantee structural rather than name-based.
    """
    return db_path.is_file() and not db_path.is_symlink()


def discover_stores(hermes_home: Path) -> tuple[StoreTarget, ...]:
    """The root store plus every live profile store under ``profiles/``.

    A profile counts only when its directory is a real (non-symlink, non-hidden)
    directory holding a real ``state.db`` file; ``kanban.db`` and every other
    database are never considered.
    """
    home = Path(hermes_home).expanduser()
    stores: list[StoreTarget] = []
    root_db = home / "state.db"
    if _is_store_file(root_db):
        stores.append(StoreTarget(name="default", home=home, db_path=root_db, is_root=True))
    profiles_root = home / "profiles"
    if profiles_root.is_dir():
        for child in sorted(profiles_root.iterdir(), key=lambda path: path.name):
            if child.name.startswith(".") or child.is_symlink() or not child.is_dir():
                continue
            db_path = child / "state.db"
            if _is_store_file(db_path):
                stores.append(StoreTarget(name=child.name, home=child, db_path=db_path))
    return tuple(stores)


def store_retention_days(store_home: Path) -> float:
    """The store's own ``sessions.retention_days`` (default 90); never raises.

    The ceiling planner's age floor is ``max(min_age_days, this)``: an override
    or a bad ``min_age_days`` can only make the floor larger, so a byte ceiling
    or row cap can never evict a session younger than the store's own TTL pass
    would take.
    """
    path = Path(store_home) / "config.yaml"
    try:
        from hermes_cli.config_backend import read_config_doc_readonly

        doc = read_config_doc_readonly(path)
    except Exception:  # health: allow BLE001 -- an absent/unreadable config falls back to the default TTL
        return DEFAULT_STORE_RETENTION_DAYS
    sessions = doc.get("sessions") if isinstance(doc, Mapping) else None
    raw = sessions.get("retention_days") if isinstance(sessions, Mapping) else None
    if raw is None or isinstance(raw, bool):
        return DEFAULT_STORE_RETENTION_DAYS
    try:
        days = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_STORE_RETENTION_DAYS
    if math.isnan(days) or days < 0:
        return DEFAULT_STORE_RETENTION_DAYS
    return days


def store_limits(target: StoreTarget, policy: SessionStorePolicy) -> StoreLimits:
    """Resolve one store's backstops (``store_overrides`` wins per key) and age floor."""
    override = policy.store_overrides.get(target.name)
    ttl_days = store_retention_days(target.home)
    max_mb = override.max_store_mb if override is not None else None
    max_sessions = policy.max_sessions
    if override is not None and override.max_sessions is not None:
        max_sessions = override.max_sessions
    max_messages = policy.max_messages
    if override is not None and override.max_messages is not None:
        max_messages = override.max_messages
    return StoreLimits(
        max_store_bytes=(max_mb * MIB) if max_mb is not None else policy.max_store_bytes,
        max_sessions=max_sessions,
        max_messages=max_messages,
        min_age_days=max(policy.min_age_days, ttl_days),
        store_retention_days=ttl_days,
        max_victims=max(1, policy.max_victims_per_store),
    )


@dataclass(frozen=True)
class SessionRow:
    """One ``sessions`` row with its stored payload, for oldest-first ordering."""

    session_id: str
    source: str
    recency: float | None
    ended_at: float | None
    pinned: bool
    archived: bool
    messages: int
    payload_bytes: int


@dataclass(frozen=True)
class StoreSizes:
    """Byte picture of one store; ``file_bytes`` is the page-based size."""

    file_bytes: int
    fs_bytes: int
    page_size: int
    page_count: int
    messages_bytes: int = 0
    fts_bytes: int = 0
    stored_text_bytes: int = 0
    freelist_count: int = 0
    freelist_bytes: int = 0

    @property
    def effective_bytes(self) -> int:
        """Live bytes: the file minus pages SQLite can reuse without growing.

        A prune only moves pages to the freelist, so a file that was just
        brought under the ceiling still has the same on-disk size.  Measuring
        the *live* bytes is what lets a second run be a no-op instead of
        deleting another ceiling's worth of history until the offline VACUUM
        runs.
        """
        return max(0, self.file_bytes - self.freelist_bytes)

    @property
    def factor(self) -> float | None:
        """Estimated file bytes freed per stored-payload byte, from dbstat.

        ``(messages + FTS) / stored text`` — the ratio RETENTION-OPTIONS.md §1
        uses for a whole-session delete.  ``None`` when there is no text to
        measure against.
        """
        if self.stored_text_bytes <= 0:
            return None
        ratio = (self.messages_bytes + self.fts_bytes) / self.stored_text_bytes
        if ratio <= 0:
            return None
        return min(ratio, _MAX_FACTOR)


def _readonly_conn(db_path: Path) -> sqlite3.Connection:
    """A read-only connection that creates no sidecars when that is safe.

    ``immutable=1`` skips WAL/journal handling, which means no ``-shm``/``-wal``
    files appear beside a quiescent copy.  It is only used when there is no
    non-empty ``-wal`` and no hot ``-journal``: either one means the main file
    is not self-contained and SQLite must read it normally.
    """
    wal = Path(str(db_path) + "-wal")
    journal = Path(str(db_path) + "-journal")
    try:
        live_wal = wal.is_file() and wal.stat().st_size > 0
    except OSError:
        live_wal = True
    try:
        hot_journal = journal.is_file()
    except OSError:
        hot_journal = True
    suffix = "&immutable=1" if not (live_wal or hot_journal) else ""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro{suffix}", uri=True, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA busy_timeout=15000")
    return conn


def _scalar(conn: sqlite3.Connection, sql: str) -> int:
    row = conn.execute(sql).fetchone()
    return int(row[0] or 0) if row is not None else 0


def _text_columns(conn: sqlite3.Connection) -> tuple[str, ...]:
    """The stored-text columns of ``messages`` that this schema actually has."""
    wanted = (
        "content", "tool_calls", "reasoning", "reasoning_content", "reasoning_details",
        "codex_reasoning_items", "codex_message_items", "api_content", "display_metadata",
        "absorbed_message_uids", "tool_call_uids",
    )
    present = {str(row[1]) for row in conn.execute("PRAGMA table_info(messages)")}
    return tuple(name for name in wanted if name in present)


def _payload_sql(conn: sqlite3.Connection) -> str:
    columns = _text_columns(conn)
    if not columns:
        return "0"
    return " + ".join(f'LENGTH(CAST(COALESCE(m."{name}", \'\') AS BLOB))' for name in columns)


def measure_sizes(conn: sqlite3.Connection, *, full: bool) -> StoreSizes:
    """Measure one store.  ``full`` adds the dbstat walk and the text scan."""
    page_size = _scalar(conn, "PRAGMA page_size")
    page_count = _scalar(conn, "PRAGMA page_count")
    freelist_count = _scalar(conn, "PRAGMA freelist_count")
    file_bytes = page_size * page_count
    fs_bytes = 0
    try:
        row = conn.execute("PRAGMA database_list").fetchone()
        if row is not None and row["file"]:
            fs_bytes = os.path.getsize(row["file"])
    except OSError:
        fs_bytes = file_bytes
    base = dict(file_bytes=file_bytes, fs_bytes=fs_bytes or file_bytes,
                page_size=page_size, page_count=page_count,
                freelist_count=freelist_count, freelist_bytes=freelist_count * page_size)
    if not full:
        return StoreSizes(**base)
    messages_bytes = 0
    fts_bytes = 0
    try:
        row = conn.execute(
            "SELECT COALESCE(SUM(CASE WHEN name = 'messages' THEN pgsize END), 0),"
            "       COALESCE(SUM(CASE WHEN name = 'messages' OR name LIKE 'messages_fts%'"
            "                        THEN pgsize END), 0)"
            "  FROM dbstat"
        ).fetchone()
        if row is not None:
            messages_bytes = int(row[0] or 0)
            fts_bytes = int(row[1] or 0) - messages_bytes
    except sqlite3.Error:
        messages_bytes = 0
        fts_bytes = 0
    payload = _payload_sql(conn)
    stored_text_bytes = _scalar(conn, f"SELECT COALESCE(SUM({payload}), 0) FROM messages m")
    sizes = StoreSizes(**base, messages_bytes=messages_bytes, fts_bytes=max(0, fts_bytes),
                       stored_text_bytes=stored_text_bytes)
    if sizes.factor is None and stored_text_bytes > 0:
        # dbstat unavailable: fall back to the whole file / stored-text ratio.
        return StoreSizes(**{**base, "messages_bytes": max(0, file_bytes), "fts_bytes": 0,
                             "stored_text_bytes": stored_text_bytes})
    return sizes


def load_session_rows(conn: sqlite3.Connection) -> tuple[SessionRow, ...]:
    """Every session with its stored payload, freshest activity and flags.

    Recency mirrors the engine's ``last_active`` expression: the freshest of
    ``last_activity_at``, the newest message timestamp and ``started_at`` (a
    rate-limited heartbeat must not make a recently used session look old).
    """
    payload = _payload_sql(conn)
    sql = f"""
        WITH per AS (
            SELECT session_id,
                   COUNT(*) AS messages,
                   SUM({payload}) AS bytes
              FROM messages m
             GROUP BY session_id
        )
        SELECT s.id AS session_id,
               COALESCE(s.source, '') AS source,
               {_RECENCY_SQL} AS recency,
               s.ended_at AS ended_at,
               COALESCE(s.pinned, 0) AS pinned,
               COALESCE(s.archived, 0) AS archived,
               COALESCE(per.messages, 0) AS messages,
               COALESCE(per.bytes, 0) AS payload_bytes
          FROM sessions s
          LEFT JOIN per ON per.session_id = s.id
    """
    rows = []
    for row in conn.execute(sql):
        rows.append(SessionRow(
            session_id=str(row["session_id"]),
            source=str(row["source"] or ""),
            recency=None if row["recency"] is None else float(row["recency"]),
            ended_at=None if row["ended_at"] is None else float(row["ended_at"]),
            pinned=bool(row["pinned"]),
            archived=bool(row["archived"]),
            messages=int(row["messages"] or 0),
            payload_bytes=int(row["payload_bytes"] or 0),
        ))
    rows.sort(key=lambda item: (item.recency is None, item.recency or 0.0, item.session_id))
    return tuple(rows)


# ---------------------------------------------------------------------------
# Pure selection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Classification:
    """The keep-set walk: every session in one bucket, eligible rows in order."""

    total: int
    skipped: Mapping[str, int]
    eligible: tuple[SessionRow, ...]
    eligible_bytes: int


def classify_sessions(
    rows: Sequence[SessionRow],
    *,
    min_age_cutoff: float,
    keep_sources: Sequence[str],
) -> Classification:
    """Bucket every row; ``eligible`` is oldest-first and delete-safe.

    Precedence: open → too young → pinned → archived → messaging → eligible.
    A row in more than one bucket is counted once, in the first bucket that
    protects it, so the receipt's skipped counts never double-count.
    """
    sources = {str(source).strip().lower() for source in keep_sources}
    skipped = {"active": 0, "no_activity": 0, "too_young": 0, "pinned": 0,
               "archived": 0, "messaging": 0}
    eligible: list[SessionRow] = []
    eligible_bytes = 0
    for row in rows:
        if row.ended_at is None:
            skipped["active"] += 1
        elif row.recency is None:
            # The engine's last_active expression is NULL: no age window can
            # ever select it, and it is never a super-old victim.
            skipped["no_activity"] += 1
        elif row.ended_at >= min_age_cutoff or row.recency >= min_age_cutoff:
            skipped["too_young"] += 1
        elif row.pinned:
            skipped["pinned"] += 1
        elif row.archived:
            skipped["archived"] += 1
        elif row.source.strip().lower() in sources:
            skipped["messaging"] += 1
        else:
            eligible.append(row)
            eligible_bytes += row.payload_bytes
    return Classification(total=len(rows), skipped=skipped, eligible=tuple(eligible),
                          eligible_bytes=eligible_bytes)


@dataclass(frozen=True)
class Selection:
    """The oldest-first prefix whose estimated reclaim covers the overshoot."""

    victims: tuple[SessionRow, ...]
    required_payload_bytes: int
    selected_payload_bytes: int
    covered: bool
    #: The ``last_active_before`` cutoff the victim set was computed at.  It is
    #: not always ``victims[-1].recency``: a ``startup_orphan_reap`` session is
    #: only selectable once its (recent) ``ended_at`` is older than the cutoff.
    cutoff: float | None = None


def select_victims(eligible: Sequence[SessionRow], *, required_payload_bytes: int,
                   factor: float, min_sessions: int = 0, min_messages: int = 0,
                   max_victims: int | None = None) -> Selection:
    """Walk ``eligible`` oldest-first until every overshoot dimension is covered.

    ``eligible`` is already oldest-first.  The last session selected is the
    one that crosses the target(s), so the run ends at or just past the ceiling
    rather than leaving a one-session shortfall; ``required_payload_bytes``
    includes the headroom band.  Coverage needs the estimated byte reclaim AND
    ``min_sessions`` rows AND ``min_messages`` messages, and the walk stops at
    ``max_victims`` rows (a covering set that needs more is not selected:
    fail-open, nothing deleted).
    """
    needed = required_payload_bytes > 0 or min_sessions > 0 or min_messages > 0
    if not needed:
        return Selection((), max(0, required_payload_bytes), 0, True)
    if factor <= 0 and required_payload_bytes > 0:
        return Selection((), max(0, required_payload_bytes), 0, False)
    rate = max(factor, 0.0)
    chosen: list[SessionRow] = []
    accumulated = 0
    messages = 0
    for row in eligible:
        if max_victims is not None and len(chosen) >= max_victims:
            break
        chosen.append(row)
        accumulated += row.payload_bytes
        messages += row.messages
        if (accumulated * rate >= required_payload_bytes
                and len(chosen) >= min_sessions and messages >= min_messages):
            return Selection(tuple(chosen), required_payload_bytes, accumulated, True,
                             cutoff=math.nextafter(chosen[-1].recency, math.inf))
    return Selection((), required_payload_bytes, accumulated, False)


@dataclass(frozen=True)
class StorePlan:
    """One store's plan; ``status`` says what will happen (or why nothing will)."""

    target: StoreTarget
    status: str
    sizes: StoreSizes | None = None
    over_by: int = 0
    classification: Classification | None = None
    selection: Selection | None = None
    detail: str = ""
    #: The ``ended_at`` floor the plan was classified and refined at
    #: (``now - effective floor``).  The delete path passes it as the engine's
    #: ``ended_before`` bound, so the age rule is enforced where the rows are
    #: actually removed, not only in the classifier that builds the manifest.
    min_age_cutoff: float | None = None
    #: The resolved per-store backstops (ceiling, row caps, effective age floor).
    limits: StoreLimits | None = None
    sessions_total: int = 0
    messages_total: int = 0
    sessions_over: int = 0
    messages_over: int = 0


def _count_rows(conn: sqlite3.Connection, table: str) -> int:
    """Total row count of one store table; 0 when the table is absent."""
    try:
        return _scalar(conn, f"SELECT COUNT(*) FROM {table}")
    except sqlite3.Error:
        return 0


def _exact_candidate_ids(target: StoreTarget, cutoff: float, min_age_cutoff: float,
                         policy: SessionStorePolicy) -> tuple[str, ...] | None:
    """The ids the engine's prune verb would select at ``cutoff`` (read-only).

    Uses the persistence layer so the whole-lineage rule (a compression
    ancestor survives while its continuation survives) and every keep rule are
    the engine's, not a second implementation.  ``min_age_cutoff`` is the
    ``ended_before`` bound: the exact set must carry the same end-age guard the
    delete does, or the dry-run manifest could omit a row the delete takes.
    ``None`` when the persistence layer is unavailable in this interpreter.
    """
    try:
        from persistence.core.errors import PersistenceError
        from persistence_assembly import open_persistence_reader
        from persistence.housekeeping.maintenance import PruneCriteria
    except ImportError:
        return None
    try:
        with open_persistence_reader(target.db_path) as store:
            candidates = store.maintenance.list_prune_candidates(
                None,
                criteria=PruneCriteria(last_active_before=cutoff, ended_before=min_age_cutoff,
                                       archived=False, exclude_sources=policy.keep_sources),
                whole_lineages=True,
            )
    except (PersistenceError, sqlite3.Error, OSError, ValueError):
        # A drifted/malformed store falls back to the raw oldest-first prefix;
        # the prune verb still enforces every keep rule on the actual write.
        return None
    return tuple(str(row.session_id) for row in candidates)


def _covers(ids: Sequence[str], reclaim: int, messages: int, *, required: int,
            min_sessions: int, min_messages: int) -> bool:
    return (reclaim >= required and len(ids) >= min_sessions
            and messages >= min_messages)


def _refine_selection(target: StoreTarget, classification: Classification,
                      sizes: StoreSizes, *, required: int, min_age_cutoff: float,
                      policy: SessionStorePolicy, min_sessions: int = 0,
                      min_messages: int = 0,
                      max_victims: int | None = None) -> tuple[Selection, str]:
    """Replace the raw prefix with the engine's exact set via binary search.

    The raw oldest-first prefix can include compression ancestors that the
    prune verb keeps while their continuation survives, so its reclaim
    over-estimates.  The exact set is monotone in the cutoff, so a binary
    search finds the smallest oldest-first cutoff whose engine selection covers
    every overshoot dimension (byte reclaim, session rows, message rows) — and
    the dry-run receipt then lists exactly what a live run would delete.

    ``probe(k)`` must cover the first k eligible rows, so its cutoff is the
    smallest float strictly above row k's recency (``nextafter``): the engine's
    ``last_active < cutoff`` bound is strict, and using the row's own recency
    selected only k-1 rows (a store whose every eligible row is needed then
    failed open to ``insufficient_eligible``).  A covering set larger than
    ``max_victims`` rows is refused (fail-open: nothing deleted).
    """
    eligible = classification.eligible
    factor = sizes.factor
    if not eligible or (factor is None and required > 0):
        return Selection((), required, 0, False), "no eligible payload"
    rate = max(factor or 0.0, 0.0)
    payload = {row.session_id: row.payload_bytes for row in eligible}
    row_messages = {row.session_id: row.messages for row in eligible}
    cache: dict[int, tuple[tuple[str, ...], int, int]] = {}

    def probe(index: int) -> tuple[tuple[str, ...], int, int]:
        if index not in cache:
            cutoff = math.nextafter(eligible[index - 1].recency, math.inf)
            ids = _exact_candidate_ids(target, cutoff, min_age_cutoff, policy)
            if ids is None:
                cache[index] = ((), -1, -1)
            else:
                cache[index] = (
                    tuple(ids),
                    int(sum(payload.get(sid, 0) for sid in ids) * rate),
                    sum(row_messages.get(sid, 0) for sid in ids),
                )
        return cache[index]

    full_ids, full_reclaim, full_messages = probe(len(eligible))
    if full_reclaim < 0:
        raw = select_victims(eligible, required_payload_bytes=required, factor=rate,
                             min_sessions=min_sessions, min_messages=min_messages,
                             max_victims=max_victims)
        if not raw.covered and max_victims is not None and len(eligible) > max_victims:
            return raw, (f"covering the overshoot needs more than the per-store victim cap "
                         f"({max_victims}); nothing deleted (fail-open)")
        return raw, "engine selector unavailable; raw oldest-first prefix used"
    if not _covers(full_ids, full_reclaim, full_messages, required=required,
                   min_sessions=min_sessions, min_messages=min_messages):
        return Selection((), required, full_reclaim, False), (
            "engine selection cannot cover the overshoot within eligible rows")
    low, high = 1, len(eligible)
    while low < high:
        middle = (low + high) // 2
        ids, reclaim, messages = probe(middle)
        if _covers(ids, reclaim, messages, required=required,
                   min_sessions=min_sessions, min_messages=min_messages):
            high = middle
        else:
            low = middle + 1
    ids, reclaim, _messages = probe(low)
    if max_victims is not None and len(ids) > max_victims:
        return Selection((), required, reclaim, False), (
            f"covering the overshoot needs {len(ids)} sessions, above the per-store victim "
            f"cap ({max_victims}); nothing deleted (fail-open)")
    chosen = set(ids)
    victims = tuple(row for row in eligible if row.session_id in chosen)
    return Selection(victims, required, reclaim, True,
                     cutoff=math.nextafter(eligible[low - 1].recency, math.inf)), (
        f"exact engine set refined over {len(cache)} cutoffs")


def _rows_over(total: int, cap: int | None) -> int:
    return max(0, total - cap) if cap is not None else 0


def _insufficient_detail(limits: StoreLimits) -> str:
    return (f"eligible ended sessions older than the {limits.min_age_days:g} d age floor "
            f"cannot cover the overshoot within the per-store victim cap "
            f"({limits.max_victims}); nothing deleted (fail-open)")


def plan_store(target: StoreTarget, policy: SessionStorePolicy, *, now: float | None = None) -> StorePlan:
    """Read one store and decide, without writing, what the backstops would evict.

    Under every backstop (effective bytes <= ceiling AND sessions <= row cap
    AND messages <= row cap) the expensive transcript scan is skipped entirely:
    all stores are touched by a nightly run, so only a store that is actually
    over pays for ``dbstat`` and the payload aggregate.

    The backstops are the store's ``retention.sessions.store_overrides`` entry
    (falling back to the globals per key) and the age floor is
    ``max(min_age_days, the store's own sessions.retention_days)`` — TTL-first:
    a ceiling or row cap can only select sessions the TTL pass would take.
    """
    now = time.time() if now is None else now
    if target.db_path.is_symlink():
        return StorePlan(target, "refused_symlink",
                         detail="store file is a symlink; refusing to open it")
    if not target.db_path.is_file():
        return StorePlan(target, "missing", detail="state.db not found")
    limits = store_limits(target, policy)
    try:
        with closing(_readonly_conn(target.db_path)) as conn:
            light = measure_sizes(conn, full=False)
            sessions_total = _count_rows(conn, "sessions")
            messages_total = _count_rows(conn, "messages")
            over_by = max(0, light.effective_bytes - limits.max_store_bytes)
            sessions_over = _rows_over(sessions_total, limits.max_sessions)
            messages_over = _rows_over(messages_total, limits.max_messages)
            if over_by == 0 and sessions_over == 0 and messages_over == 0:
                return StorePlan(target, "under_ceiling", sizes=light, limits=limits,
                                 sessions_total=sessions_total,
                                 messages_total=messages_total)
            sizes = measure_sizes(conn, full=True)
            rows = load_session_rows(conn)
    except (sqlite3.Error, OSError) as exc:
        return StorePlan(target, "error", detail=f"{type(exc).__name__}: {exc}")
    over_by = max(0, sizes.effective_bytes - limits.max_store_bytes)
    factor = sizes.factor
    min_age_cutoff = now - limits.min_age_days * 86400.0
    classification = classify_sessions(rows, min_age_cutoff=min_age_cutoff,
                                       keep_sources=policy.keep_sources)
    base = dict(sizes=sizes, over_by=over_by, classification=classification, limits=limits,
                sessions_total=sessions_total, messages_total=messages_total,
                sessions_over=sessions_over, messages_over=messages_over,
                min_age_cutoff=min_age_cutoff)
    required = over_by + policy.headroom_bytes if over_by > 0 else 0
    if factor is None and over_by > 0:
        return StorePlan(target, "no_factor",
                         detail="no stored text to derive a reclaim factor from", **base)
    rate = max(factor or 0.0, 0.0)
    selection = select_victims(classification.eligible, required_payload_bytes=required,
                               factor=rate, min_sessions=sessions_over,
                               min_messages=messages_over, max_victims=limits.max_victims)
    if not selection.covered:
        return StorePlan(target, "insufficient_eligible", selection=selection, **base,
                         detail=_insufficient_detail(limits))
    refined, detail = _refine_selection(target, classification, sizes, required=required,
                                        min_age_cutoff=min_age_cutoff, policy=policy,
                                        min_sessions=sessions_over, min_messages=messages_over,
                                        max_victims=limits.max_victims)
    if not refined.covered:
        return StorePlan(target, "insufficient_eligible", selection=refined, detail=detail,
                         **base)
    return StorePlan(target, "planned", selection=refined, detail=detail, **base)


# ---------------------------------------------------------------------------
# Root backup gate (precondition for any live write to the root store)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BackupGateResult:
    checked: bool
    ok: bool
    path: str | None = None
    age_hours: float | None = None
    integrity: str | None = None
    reason: str = ""


_BACKUP_GLOBS = ("state.db", "hermes/state.db", "*/state.db", "*/hermes/state.db",
                 "latest/hermes/state.db")


def _candidate_backups(root: str) -> Iterable[Path]:
    base = Path(root).expanduser()
    for pattern in _BACKUP_GLOBS:
        try:
            yield from base.glob(pattern)
        except OSError:
            continue


def root_backup_gate(
    policy: SessionStorePolicy,
    *,
    now: float | None = None,
    check_integrity: bool | None = None,
) -> BackupGateResult:
    """Find the newest backup that satisfies the root-store rollback gate."""
    if not policy.root_backup_require:
        return BackupGateResult(checked=False, ok=True, reason="gate disabled by policy")
    now = time.time() if now is None else now
    verify = policy.root_backup_verify_integrity if check_integrity is None else check_integrity
    newest: tuple[float, Path] | None = None
    for path in _candidate_backups_iter(policy.root_backup_paths):
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if newest is None or mtime > newest[0]:
            newest = (mtime, path)
    if newest is None:
        return BackupGateResult(checked=True, ok=False,
                                reason=f"no state.db under {list(policy.root_backup_paths)}")
    mtime, path = newest
    age_hours = max(0.0, (now - mtime) / 3600.0)
    if age_hours > policy.root_backup_max_age_hours:
        return BackupGateResult(checked=True, ok=False, path=str(path), age_hours=age_hours,
                                reason=f"newest backup is {age_hours:.1f} h old "
                                       f"(max {policy.root_backup_max_age_hours:g} h)")
    integrity = "not_checked"
    if verify:
        integrity = _backup_integrity(path)
        if integrity != "ok":
            return BackupGateResult(checked=True, ok=False, path=str(path), age_hours=age_hours,
                                    integrity=integrity,
                                    reason=f"PRAGMA integrity_check returned {integrity!r}")
    return BackupGateResult(checked=True, ok=True, path=str(path), age_hours=age_hours,
                            integrity=integrity, reason="")


def _candidate_backups_iter(roots: Sequence[str]) -> Iterable[Path]:
    for root in roots:
        yield from _candidate_backups(root)


def _backup_integrity(path: Path) -> str:
    """``PRAGMA integrity_check`` on a backup, read-only and sidecar-free.

    The full check (not ``quick_check``) is what the activation contract
    requires: a backup may only gate a live root-store prune when its complete
    integrity check passes, indexes included.
    """
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True, timeout=120.0)
    except sqlite3.Error as exc:
        return f"open_failed: {exc}"
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        return str(row[0]) if row is not None else "empty"
    except sqlite3.Error as exc:
        return f"check_failed: {exc}"
    finally:
        conn.close()


_ABSENT_ERRNOS = (errno.ENOENT, errno.ENOTDIR)


def _profile_backup_candidates(base: Path, name: str) -> tuple[list[tuple[float, Path]], list[str]]:
    """Candidate ``(mtime, state.db)`` copies under one backup root, plus unreadable paths.

    The fleet snapshot layout is ``<snapshot>/hermes/profiles/<name>/state.db``,
    where ``<snapshot>`` is a dated directory (``<root>/<YYYY-MM-DD>``), the
    ``latest`` symlink beside it, or the root itself when ``profile_backup_paths``
    names a snapshot directory.  The root is listed with ``os.scandir`` rather
    than ``Path.glob`` so an unreachable mount (EIO/ESTALE/EACCES) is reported
    instead of silently reading as "no backup": glob swallows ``OSError``.
    Dot-prefixed entries (``.staging``, ``.partial-*``) are not snapshots, as
    under the old glob.  A path that simply does not exist is not an error.
    """
    try:
        entries = list(os.scandir(base))
    except OSError as exc:
        if exc.errno in _ABSENT_ERRNOS:
            return [], []
        return [], [f"{base}: {type(exc).__name__}: {exc}"]
    snapshots = [base] + [Path(entry.path) for entry in entries if not entry.name.startswith(".")]
    candidates: list[tuple[float, Path]] = []
    unreadable: list[str] = []
    for snapshot in snapshots:
        path = snapshot / "hermes" / "profiles" / name / "state.db"
        try:
            candidates.append((path.stat().st_mtime, path))
        except OSError as exc:
            if exc.errno not in _ABSENT_ERRNOS:
                unreadable.append(f"{path}: {type(exc).__name__}: {exc}")
    return candidates, unreadable


def _profile_manifest_entry(backup_path: Path, name: str) -> Mapping[str, Any] | None:
    """The ``PROFILE-STORES.json`` entry for ``name`` beside a snapshot copy."""
    manifest = backup_path.parent.parent / _PROFILE_MANIFEST_NAME
    try:
        doc = json.loads(manifest.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    stores = doc.get("stores") if isinstance(doc, Mapping) else None
    entry = stores.get(name) if isinstance(stores, Mapping) else None
    return entry if isinstance(entry, Mapping) else None


def _profile_entry_epoch(entry: Mapping[str, Any] | None) -> float | None:
    if entry is None:
        return None
    try:
        epoch = float(entry.get("carried_at_epoch"))
    except (TypeError, ValueError):
        return None
    return epoch if epoch > 0 else None


def _quick_check(path: Path) -> str:
    """Bounded ``PRAGMA quick_check`` on a backup copy, read-only and sidecar-free."""
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True, timeout=120.0)
    except sqlite3.Error as exc:
        return f"open_failed: {exc}"
    try:
        row = conn.execute("PRAGMA quick_check").fetchone()
        return str(row[0]) if row is not None else "empty"
    except sqlite3.Error as exc:
        return f"check_failed: {exc}"
    finally:
        conn.close()


def profile_backup_gate(
    target: StoreTarget,
    gate_policy: StoreBackupGatePolicy,
    *,
    now: float | None = None,
) -> BackupGateResult:
    """Find the newest attested off-SD Layer-2 snapshot copy for a profile store.

    The copy must be under ``profile_backup_paths`` at
    ``<snapshot>/hermes/profiles/<name>/state.db`` — ``<snapshot>`` is a dated
    directory, the ``latest`` symlink beside it, or the root itself — fresh
    within ``profile_backup_max_age_hours`` from its manifest
    ``carried_at_epoch`` (file mtime fallback), and attested by its
    ``PROFILE-STORES.json`` entry: a carried status, ``quick_check == "ok"`` and
    ``dst_bytes`` equal to the file size.  An unreadable manifest falls back to
    a direct ``quick_check`` on the copy; a root or copy that cannot be read
    fails closed as ``profile_backup_unreadable``; any other gap fails closed
    with a coded reason.
    """
    if not gate_policy.enabled:
        return BackupGateResult(checked=False, ok=True, reason="gate disabled by policy")
    now = time.time() if now is None else now
    newest: tuple[float, Path] | None = None
    unreadable: list[str] = []
    for root in gate_policy.profile_backup_paths:
        base = Path(root).expanduser()
        candidates, root_errors = _profile_backup_candidates(base, target.name)
        unreadable.extend(root_errors)
        for mtime, path in candidates:
            if newest is None or mtime > newest[0]:
                newest = (mtime, path)
    if newest is None:
        if unreadable:
            return BackupGateResult(
                checked=True, ok=False,
                reason=f"profile_backup_unreadable: cannot read backup copy for profile "
                       f"{target.name!r} ({'; '.join(unreadable)})")
        return BackupGateResult(
            checked=True, ok=False,
            reason=f"profile_backup_missing: no state.db for profile {target.name!r} under "
                   f"{list(gate_policy.profile_backup_paths)}")
    path = newest[1]
    entry = _profile_manifest_entry(path, target.name)
    epoch = _profile_entry_epoch(entry)
    if epoch is None:
        try:
            epoch = path.stat().st_mtime
        except OSError:
            epoch = None
    if epoch is None:
        return BackupGateResult(checked=True, ok=False, path=str(path),
                                reason=f"profile_backup_unreadable: cannot stat {path}")
    age_hours = max(0.0, (now - epoch) / 3600.0)
    if age_hours > gate_policy.profile_backup_max_age_hours:
        return BackupGateResult(
            checked=True, ok=False, path=str(path), age_hours=age_hours,
            reason=f"profile_backup_stale: copy is {age_hours:.1f} h old "
                   f"(max {gate_policy.profile_backup_max_age_hours:g} h)")
    try:
        size = path.stat().st_size
    except OSError:
        size = -1
    if entry is None:
        integrity = _quick_check(path)
        if integrity != "ok":
            return BackupGateResult(
                checked=True, ok=False, path=str(path), age_hours=age_hours,
                integrity=integrity,
                reason="profile_backup_unattested: manifest entry absent and PRAGMA "
                       f"quick_check returned {integrity!r}")
        return BackupGateResult(checked=True, ok=True, path=str(path), age_hours=age_hours,
                                integrity=integrity, reason="manifest_unreadable_quick_check")
    status = str(entry.get("status") or "")
    if status not in _PROFILE_BACKUP_STATUSES:
        return BackupGateResult(
            checked=True, ok=False, path=str(path), age_hours=age_hours,
            reason=f"profile_backup_status: manifest status {status or 'missing'!r} is not a "
                   f"carried snapshot copy")
    integrity = str(entry.get("quick_check") or "missing")
    if integrity != "ok":
        return BackupGateResult(
            checked=True, ok=False, path=str(path), age_hours=age_hours, integrity=integrity,
            reason="profile_backup_unattested: manifest entry has no quick_check=ok attestation "
                   f"(got {integrity!r})")
    try:
        recorded = int(entry.get("dst_bytes"))
    except (TypeError, ValueError):
        recorded = None
    if recorded is None or recorded != size:
        return BackupGateResult(
            checked=True, ok=False, path=str(path), age_hours=age_hours, integrity=integrity,
            reason=f"profile_backup_size_mismatch: manifest dst_bytes={entry.get('dst_bytes')!r} "
                   f"vs file {size}")
    return BackupGateResult(checked=True, ok=True, path=str(path), age_hours=age_hours,
                            integrity=integrity, reason="")


def store_backup_gate(
    target: StoreTarget,
    policy: SessionStorePolicy,
    *,
    now: float | None = None,
    check_integrity: bool | None = None,
) -> BackupGateResult:
    """The per-store backup gate: root uses ``root_backup_*``, a profile its manifest."""
    if target.is_root:
        return root_backup_gate(policy, now=now, check_integrity=check_integrity)
    return profile_backup_gate(target, policy.store_backup_gate, now=now)


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StoreReport:
    """The durable per-store outcome (also the receipt's ``stores[]`` row)."""

    store: str
    path: str
    status: str
    size_before: int
    effective_before: int
    freelist_bytes: int
    size_after: int | None
    ceiling: int
    over_by: int
    factor: float | None
    rows_considered: int
    rows_eligible: int
    rows_selected: int
    rows_deleted: int
    skipped: Mapping[str, int]
    reclaimed_bytes_estimate: int
    reclaimed_bytes_measured: int
    dry_run: bool
    effective_after: int | None = None
    backup_gate: Mapping[str, Any] = field(default_factory=dict)
    candidates: tuple[Mapping[str, Any], ...] = ()
    detail: str = ""
    #: Selected rows the delete verb refused (a live write guard or a retire
    #: guard).  They stay in the manifest and in ``rows_selected`` and are
    #: reported here so ``rows_selected == rows_deleted + rows_refused`` holds.
    rows_refused: int = 0
    refused_ids: tuple[str, ...] = ()
    #: Rows the delete removed that the manifest did not list.  Must be empty:
    #: a non-empty value means the plan and the delete predicates diverged.
    unlisted_deleted_ids: tuple[str, ...] = ()
    deleted_ids: tuple[str, ...] = ()
    #: Row counts vs the store's own caps (``None`` cap = no cap) and the age
    #: floor the plan was classified at (``max(min_age_days, store TTL)``).
    sessions_total: int = 0
    messages_total: int = 0
    sessions_cap: int | None = None
    messages_cap: int | None = None
    sessions_over: int = 0
    messages_over: int = 0
    age_floor_days: float | None = None


def _candidate_rows(rows: Sequence[SessionRow]) -> tuple[dict[str, Any], ...]:
    return tuple(
        {"session_id": row.session_id, "last_active": row.recency, "source": row.source,
         "messages": row.messages, "payload_bytes": row.payload_bytes}
        for row in rows
    )


def _report_for_plan(plan: StorePlan, policy: SessionStorePolicy, *, dry_run: bool,
                     status: str | None = None, dry_deleted: int = 0,
                     size_after: int | None = None, effective_after: int | None = None,
                     reclaimed_measured: int = 0,
                     victims: Sequence[SessionRow] | None = None,
                     detail: str = "", backup_gate: Mapping[str, Any] | None = None,
                     refused_ids: Sequence[str] = (),
                     unlisted_deleted_ids: Sequence[str] = (),
                     deleted_ids: Sequence[str] = ()) -> StoreReport:
    sizes = plan.sizes
    classification = plan.classification
    selection = plan.selection
    chosen = tuple(victims) if victims is not None else (
        selection.victims if selection is not None and status != "insufficient_eligible" else ()
    )
    factor = sizes.factor if sizes is not None else None
    estimate = int(sum(row.payload_bytes for row in chosen) * factor) if factor else 0
    size_before = max(sizes.fs_bytes, sizes.file_bytes) if sizes is not None else 0
    limits = plan.limits
    return StoreReport(
        store=plan.target.name,
        path=str(plan.target.db_path),
        status=status or plan.status,
        size_before=size_before,
        effective_before=sizes.effective_bytes if sizes is not None else 0,
        freelist_bytes=sizes.freelist_bytes if sizes is not None else 0,
        size_after=size_after,
        effective_after=effective_after,
        ceiling=limits.max_store_bytes if limits is not None else policy.max_store_bytes,
        over_by=plan.over_by,
        factor=factor,
        rows_considered=classification.total if classification is not None else 0,
        rows_eligible=len(classification.eligible) if classification is not None else 0,
        rows_selected=len(chosen),
        rows_deleted=dry_deleted,
        skipped=(dict(classification.skipped) if classification is not None else
                 {"active": 0, "no_activity": 0, "too_young": 0, "pinned": 0,
                  "archived": 0, "messaging": 0}),
        reclaimed_bytes_estimate=estimate,
        reclaimed_bytes_measured=reclaimed_measured,
        dry_run=dry_run,
        backup_gate=dict(backup_gate or {}),
        candidates=_candidate_rows(chosen),
        detail=detail or plan.detail,
        rows_refused=len(refused_ids),
        refused_ids=tuple(refused_ids),
        unlisted_deleted_ids=tuple(unlisted_deleted_ids),
        deleted_ids=tuple(deleted_ids),
        sessions_total=plan.sessions_total,
        messages_total=plan.messages_total,
        sessions_cap=limits.max_sessions if limits is not None else policy.max_sessions,
        messages_cap=limits.max_messages if limits is not None else policy.max_messages,
        sessions_over=plan.sessions_over,
        messages_over=plan.messages_over,
        age_floor_days=limits.min_age_days if limits is not None else policy.min_age_days,
    )


def _prune_criteria(cutoff: float, min_age_cutoff: float,
                    policy: SessionStorePolicy) -> Any:
    """The one criteria object both the exact-set probe and the delete use."""
    from persistence.housekeeping.maintenance import PruneCriteria
    return PruneCriteria(last_active_before=cutoff, ended_before=min_age_cutoff,
                         archived=False, exclude_sources=policy.keep_sources)


def _exact_candidates(store: Any, cutoff: float, min_age_cutoff: float,
                      policy: SessionStorePolicy) -> tuple[Any, ...]:
    return store.maintenance.list_prune_candidates(
        None,
        criteria=_prune_criteria(cutoff, min_age_cutoff, policy),
        whole_lineages=True,
    )


def _try_acquire_store_lock(target: StoreTarget) -> tuple[str, Any]:
    """Acquire the store's auto-maintenance flock through the admin door.

    ``("held", (admin, handle))`` / ``("busy", None)`` when another maintenance
    pass holds it / ``("unavailable", None)`` when the backend has no physical
    admin (the prune proceeds; the prune verb keeps its own write guards).
    """
    from persistence.core.admin import AdminUnsupported
    from persistence_assembly import open_store_admin, profile_scope

    admin = open_store_admin(profile_scope(home=target.home), read_only=False)
    if isinstance(admin, AdminUnsupported):
        return "unavailable", None
    handle = admin.try_acquire_auto_maintenance_lock()
    if handle is None:
        return "busy", None
    return "held", (admin, handle)


def _release_store_lock(held: Any) -> None:
    if held is not None:
        admin, handle = held
        admin.release_auto_maintenance_lock(handle)


def apply_store_plan(plan: StorePlan, policy: SessionStorePolicy, *,
                     now: float | None = None) -> StoreReport:
    """Delete one planned victim set through the persistence prune verb.

    The manifest is written by the caller before this runs (it covers every
    store); this function only mutates the one store it was given.  The pass
    holds the store's ``<db>.auto-maintenance.lock`` flock — the same lock the
    native auto-prune takes — so a held lock is ``skipped_lock_held``, never a
    blocking wait.
    """
    if plan.status != "planned" or plan.selection is None:
        return _report_for_plan(plan, policy, dry_run=False,
                                status=plan.status if plan.status != "planned" else "no_victims")
    try:
        state, held = _try_acquire_store_lock(plan.target)
    except Exception as exc:  # health: allow BLE001 -- a failing admin door must skip the store, never write lock-free
        return _report_for_plan(
            plan, policy, dry_run=False, status="skipped_lock_held",
            detail=f"auto-maintenance lock unavailable: {type(exc).__name__}: {exc}")
    if state == "busy":
        return _report_for_plan(
            plan, policy, dry_run=False, status="skipped_lock_held",
            detail="another maintenance pass holds the store's auto-maintenance lock")
    try:
        return _apply_store_plan_locked(plan, policy, now=now)
    finally:
        _release_store_lock(held)


def _apply_store_plan_locked(plan: StorePlan, policy: SessionStorePolicy, *,
                             now: float | None = None) -> StoreReport:
    """``apply_store_plan`` body, run while the store's maintenance flock is held."""
    cutoff = plan.selection.cutoff
    if cutoff is None:
        cutoff = math.nextafter(plan.selection.victims[-1].recency, math.inf)
    min_age_cutoff = plan.min_age_cutoff
    if min_age_cutoff is None:
        reference = time.time() if now is None else now
        min_age_cutoff = reference - policy.min_age_days * 86400.0
    try:
        from persistence_assembly import open_persistence, profile_scope
        from session_retention import after_sessions_removed
    except ImportError as exc:  # pragma: no cover - repository always ships these
        return _report_for_plan(plan, policy, dry_run=False, status="error",
                                detail=f"persistence import failed: {exc}")
    try:
        with open_persistence(profile_scope(home=plan.target.home), eager=True) as store:
            # Both calls use ONE criteria object: the ended-age guard the
            # classifier applied is now the engine's ``ended_before`` bound, so
            # the set the manifest lists is the set the delete takes.
            criteria = _prune_criteria(cutoff, min_age_cutoff, policy)
            candidates = _exact_candidates(store, cutoff, min_age_cutoff, policy)
            outcome = store.maintenance.prune_sessions(
                None,
                criteria=criteria,
                exclude_active_write_guards=True,
                media_root=str(plan.target.home / "cache" / "documents" / "native-inputs"),
            )
            after = _store_fs_bytes(plan.target.db_path)
            after_effective = _light_effective_bytes(plan.target.db_path)
            measured = max(0, int((plan.sizes.fs_bytes if plan.sizes else 0) - after))
            deleted = {str(session_id) for session_id in outcome.deleted_ids}
            after_sessions_removed(store, plan.target.home, outcome.deleted_ids, reason="prune",
                                   sessions_dir=plan.target.home / "sessions")
        chosen = tuple(plan.classification.eligible) if plan.classification else ()
        planned = [row for row in chosen if row.session_id in
                   {victim.session_id for victim in plan.selection.victims}]
        planned_ids = {row.session_id for row in planned}
        refused = sorted(planned_ids - deleted)
        unlisted = sorted(deleted - planned_ids)
        detail = (f"{len(candidates)} exact candidates, {len(deleted)} deleted"
                  f"{f', {len(refused)} refused by a write/retire guard' if refused else ''}"
                  f"{f', {len(unlisted)} deleted but not in the manifest' if unlisted else ''}")
        return _report_for_plan(
            plan, policy, dry_run=False,
            status="pruned" if not unlisted else "pruned_unlisted",
            dry_deleted=outcome.count,
            size_after=after, effective_after=after_effective,
            reclaimed_measured=measured,
            victims=planned,
            refused_ids=refused,
            unlisted_deleted_ids=unlisted,
            deleted_ids=sorted(deleted),
            detail=detail,
        )
    except (sqlite3.Error, OSError, ValueError, ImportError) as exc:
        return _report_for_plan(plan, policy, dry_run=False, status="error",
                                detail=f"{type(exc).__name__}: {exc}")


def _store_fs_bytes(db_path: Path) -> int:
    try:
        return db_path.stat().st_size
    except OSError:
        return 0


def _light_effective_bytes(db_path: Path) -> int | None:
    """Live bytes after a prune (file minus reusable pages); None on failure."""
    try:
        with closing(_readonly_conn(db_path)) as conn:
            return measure_sizes(conn, full=False).effective_bytes
    except (sqlite3.Error, OSError):
        return None


# ---------------------------------------------------------------------------
# Manifest, receipt, report
# ---------------------------------------------------------------------------

def _stamp(now: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now))


def _iso(epoch: float | None) -> str:
    if epoch is None:
        return ""
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(epoch))


def policy_line(policy: SessionStorePolicy) -> str:
    return (f"max_store_mb={policy.max_store_bytes // MIB}, "
            f"min_age_days={policy.min_age_days:g}, "
            f"headroom_mb={policy.headroom_bytes // MIB}, "
            f"keep_sources=[{','.join(policy.keep_sources)}]")


def write_manifest(path: Path, reports: Sequence[StoreReport], *,
                   policy: SessionStorePolicy, now: float, dry_run: bool) -> None:
    """Write the victim manifest BEFORE any delete; one line per candidate row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# session-store retention — {_stamp(now)} — "
              f"{'DRY RUN (nothing deleted)' if dry_run else 'APPLY'}")
    lines = [header, "# policy: " + policy_line(policy), "# store\tbytes\tmessages\t"
             "session_id\tlast_active\tsource"]
    total = 0
    for report in reports:
        for candidate in report.candidates:
            lines.append(
                f"{report.store}\t{candidate['payload_bytes']}\t{candidate['messages']}\t"
                f"{candidate['session_id']}\t{_iso(candidate['last_active'])}\t{candidate['source']}"
            )
            total += int(candidate["payload_bytes"])
    lines.append(f"# totals: stores={len(reports)} selected="
                 f"{sum(report.rows_selected for report in reports)} payload_bytes={total} "
                 f"deleted={sum(report.rows_deleted for report in reports)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_manifest(path: Path, lines: Iterable[str]) -> None:
    """Append outcome lines to a manifest already written before the delete."""
    try:
        with path.open("a", encoding="utf-8") as handle:
            for line in lines:
                handle.write(line + "\n")
    except OSError:
        return


def default_paths(hermes_home: Path, *, now: float, dry_run: bool) -> tuple[Path, Path]:
    """Default receipt and manifest paths under ``<home>/state/retention``."""
    base = Path(hermes_home).expanduser() / "state" / "retention"
    stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime(now))
    suffix = ".dryrun" if dry_run else ""
    return (base / f"session-retention-{stamp}{suffix}.json",
            base / f"session-retention-{stamp}{suffix}.manifest.txt")


def write_receipt(path: Path, receipt: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _over_ceiling(report: StoreReport) -> bool:
    """Whether a store is over its ceiling, on the same measure as the decision.

    The decision (``plan_store``) compares *live* bytes; a posted-prune store has
    the same file size, so comparing ``size_before`` here reported
    ``over_ceiling=1`` for a store the receipt itself called ``under_ceiling``.
    ``effective_before`` is 0 only on the paths that skip measuring (kill switch,
    missing store): there the file size is the only fact available.
    """
    measured = report.effective_before or report.size_before
    return measured > report.ceiling


def readiness(reports: Sequence[StoreReport]) -> dict[str, Any]:
    """The G3b/G5b gate arithmetic: ready only with no breach, no victim and every gate ok.

    ``phase1_ready`` and ``phase2_ready`` carry the same predicate — a dry run
    is evaluated under whichever candidate policy it was invoked with — so a
    receipt that reports ``true`` is the activation evidence for that policy.
    """
    not_ready: list[dict[str, Any]] = []
    for report in reports:
        reasons: list[str] = []
        if report.status not in {"under_ceiling", "dry_run"}:
            reasons.append(f"status={report.status}")
        if report.over_by:
            reasons.append(f"over_by={report.over_by}")
        if report.sessions_over:
            reasons.append(f"sessions_over={report.sessions_over}")
        if report.messages_over:
            reasons.append(f"messages_over={report.messages_over}")
        if report.rows_selected:
            reasons.append(f"rows_selected={report.rows_selected}")
        gate = report.backup_gate or {}
        if gate.get("checked") and not gate.get("ok"):
            reasons.append("backup_gate")
        if reasons:
            not_ready.append({"store": report.store, "reasons": reasons})
    ready = bool(reports) and not not_ready
    return {"phase1_ready": ready, "phase2_ready": ready, "stores_not_ready": not_ready}


def build_receipt(reports: Sequence[StoreReport], policy: SessionStorePolicy, *,
                  now: float, started: float, dry_run: bool,
                  kill_switch: bool) -> dict[str, Any]:
    over = [report for report in reports if _over_ceiling(report)]
    return {
        "tool": _TOOL_NAME,
        "version": _RECEIPT_VERSION,
        "started_at": _stamp(started),
        "finished_at": _stamp(now),
        "dry_run": dry_run,
        "kill_switch": kill_switch,
        "policy": {
            "max_store_mb": policy.max_store_bytes // MIB,
            "min_age_days": policy.min_age_days,
            "headroom_mb": policy.headroom_bytes // MIB,
            "keep_sources": list(policy.keep_sources),
            "root_backup_require": policy.root_backup_require,
            "root_backup_max_age_hours": policy.root_backup_max_age_hours,
            "root_backup_paths": list(policy.root_backup_paths),
            "max_sessions": policy.max_sessions,
            "max_messages": policy.max_messages,
            "max_victims_per_store": policy.max_victims_per_store,
            "store_overrides": {
                name: asdict(override) for name, override in policy.store_overrides.items()
            },
            "store_backup_gate": asdict(policy.store_backup_gate),
        },
        "fleet": {
            "stores": len(reports),
            "over_ceiling": len(over),
            "bytes_before": sum(report.size_before for report in reports),
            "bytes_after": sum((report.size_after if report.size_after is not None
                                else report.size_before) for report in reports),
            "ceiling_bytes": policy.max_store_bytes * len(reports),
            "cap_sum_mb": sum(report.ceiling for report in reports) // MIB,
            "ceiling_mb": policy.max_store_bytes * len(reports) // MIB,
            "reclaimed_bytes": sum(report.reclaimed_bytes_estimate for report in reports),
            "rows_selected": sum(report.rows_selected for report in reports),
            "rows_refused": sum(report.rows_refused for report in reports),
            "rows_deleted": sum(report.rows_deleted for report in reports),
        },
        "readiness": readiness(reports),
        "stores": [asdict(report) for report in reports],
    }


def format_receipt(receipt: Mapping[str, Any]) -> str:
    """Human-readable summary of a receipt (mirrors the persisted JSON)."""
    fleet = receipt.get("fleet", {})
    mode = "DRY RUN — nothing deleted" if receipt.get("dry_run") else "APPLY"
    lines = [f"session-store retention — {mode} — {receipt.get('finished_at', '')}"]
    if receipt.get("kill_switch"):
        lines.append(f"  kill switch ({KILL_SWITCH_ENV}) is set: every store skipped")
    lines.append(
        f"  fleet: {fleet.get('stores', 0)} store(s), {fleet.get('over_ceiling', 0)} over ceiling, "
        f"{_mb(fleet.get('bytes_before', 0))} MB before, {_mb(fleet.get('bytes_after', 0))} MB after, "
        f"{_mb(fleet.get('reclaimed_bytes', 0))} MB estimated reclaimed, "
        f"{fleet.get('rows_deleted', 0)} row(s) deleted"
    )
    for store in receipt.get("stores", []):
        skipped = store.get("skipped", {})
        gate = store.get("backup_gate") or {}
        gate_text = ""
        if gate.get("checked") is False and gate.get("reason"):
            gate_text = f", backup_gate={gate['reason']}"
        elif gate.get("checked") and not gate.get("ok"):
            gate_text = f", backup_gate=FAIL ({gate.get('reason')})"
        lines.append(
            f"  [{store.get('store')}] {store.get('status')} {_mb(store.get('size_before', 0))} MB "
            f"(live {_mb(store.get('effective_before', 0))} MB, ceiling "
            f"{_mb(store.get('ceiling', 0))} MB, over {_mb(store.get('over_by', 0))} MB): "
            f"considered={store.get('rows_considered', 0)} eligible={store.get('rows_eligible', 0)} "
            f"selected={store.get('rows_selected', 0)} refused={store.get('rows_refused', 0)} "
            f"deleted={store.get('rows_deleted', 0)} "
            f"skipped={skipped} reclaimed≈{_mb(store.get('reclaimed_bytes_estimate', 0))} MB"
            f"{gate_text}"
        )
        if store.get("detail"):
            lines.append(f"    {store['detail']}")
        if store.get("effective_after") is not None:
            lines.append(f"    live after: {_mb(store['effective_after'])} MB")
    return "\n".join(lines)


def _mb(value: object) -> int:
    try:
        return int(int(value) / MIB)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def receipt_summary_line(receipt: Mapping[str, Any]) -> str:
    """One greppable ``key=value`` line for cron logs and the structured logger.

    Same facts as the JSON receipt, one line: a scheduled run's outcome can be
    found with ``grep session-retention`` without parsing a multi-line blob.
    """
    fleet = receipt.get("fleet") or {}
    stores = receipt.get("stores") or []
    mode = "dry-run" if receipt.get("dry_run") else "apply"
    skipped = ",".join(
        f"{store.get('store')}:{store.get('status')}"
        for store in stores
        if str(store.get("status", "")).startswith("skipped")
    ) or "-"
    return (
        f"session-retention mode={mode} stores={fleet.get('stores', 0)} "
        f"over_ceiling={fleet.get('over_ceiling', 0)} "
        f"selected={sum(int(store.get('rows_selected', 0) or 0) for store in stores)} "
        f"refused={fleet.get('rows_refused', 0)} "
        f"deleted={fleet.get('rows_deleted', 0)} "
        f"reclaimed_mb={_mb(fleet.get('reclaimed_bytes', 0))} "
        f"kill_switch={str(bool(receipt.get('kill_switch'))).lower()} "
        f"skipped={skipped} receipt={receipt.get('receipt_path')}"
    )


def _log_receipt(receipt: Mapping[str, Any]) -> None:
    """Emit the run through the structured logger (and a warning per gate skip)."""
    level = logging.WARNING if receipt.get("kill_switch") else logging.INFO
    logger.log(level, "%s", receipt_summary_line(receipt))
    for store in receipt.get("stores") or []:
        if store.get("status") == "skipped_backup_gate":
            gate = store.get("backup_gate") or {}
            logger.warning(
                "session-retention: store %s skipped — backup gate: %s",
                store.get("store"), gate.get("reason") or "no fresh attested backup",
            )


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def run_session_store_retention(
    hermes_home: Path,
    *,
    policy: SessionStorePolicy | None = None,
    dry_run: bool = True,
    now: float | None = None,
    stores: Sequence[StoreTarget] | None = None,
    store_names: Sequence[str] | None = None,
    receipt_path: Path | None = None,
    manifest_path: Path | None = None,
    verify_backup_integrity: bool = False,
) -> dict[str, Any]:
    """Plan every store, write the manifest, apply (or not), write the receipt.

    Importable from the maintenance/reaper path: the only required argument is
    the real Hermes home.  The sibling scheduling card decides cadence and
    passes ``dry_run=False`` only after a dry-run-only activation cycle.
    """
    started = time.time()
    now = started if now is None else now
    policy = policy or SessionStorePolicy()
    targets = tuple(stores) if stores is not None else discover_stores(hermes_home)
    if store_names:
        wanted = {name.strip() for name in store_names if name.strip()}
        targets = tuple(target for target in targets if target.name in wanted)
    default_receipt, default_manifest = default_paths(hermes_home, now=now, dry_run=dry_run)
    receipt_path = receipt_path or default_receipt
    manifest_path = manifest_path or default_manifest
    if kill_switch_active():
        reports = tuple(
            StoreReport(
                store=target.name, path=str(target.db_path), status="skipped_kill_switch",
                size_before=_store_fs_bytes(target.db_path), effective_before=0,
                freelist_bytes=0, size_after=None,
                ceiling=policy.max_store_bytes, over_by=0, factor=None,
                rows_considered=0, rows_eligible=0, rows_selected=0, rows_deleted=0,
                skipped={"active": 0, "no_activity": 0, "too_young": 0, "pinned": 0,
                         "archived": 0, "messaging": 0},
                reclaimed_bytes_estimate=0, reclaimed_bytes_measured=0, dry_run=dry_run,
                detail=f"{KILL_SWITCH_ENV} is set",
            )
            for target in targets
        )
        receipt = build_receipt(reports, policy, now=time.time(), started=started,
                                dry_run=dry_run, kill_switch=True)
        receipt["manifest_path"] = None
        receipt["receipt_path"] = str(receipt_path)
        write_receipt(receipt_path, receipt)
        _log_receipt(receipt)
        return receipt

    plans = [plan_store(target, policy, now=now) for target in targets]
    # The per-store backup gate is recorded for EVERY store in every mode: a dry
    # run attests at age/manifest level (no multi-minute integrity scan), a live
    # run also runs the root full integrity check, and either mode forces it on
    # with verify_backup_integrity (the G4a activation receipt).
    check_integrity: bool | None = None
    if verify_backup_integrity:
        check_integrity = True
    elif dry_run:
        check_integrity = False
    manifest_reports: list[StoreReport] = []
    ready: list[StorePlan] = []
    gates: dict[str, dict[str, Any]] = {}
    for plan in plans:
        result = store_backup_gate(plan.target, policy, now=now, check_integrity=check_integrity)
        gate: dict[str, Any] = {"checked": result.checked, "ok": result.ok, "path": result.path,
                                "age_hours": result.age_hours, "integrity": result.integrity,
                                "reason": result.reason}
        gates[plan.target.name] = gate
        if plan.status == "planned" and plan.selection is not None:
            if not dry_run and not result.ok:
                manifest_reports.append(_report_for_plan(
                    plan, policy, dry_run=dry_run, status="skipped_backup_gate",
                    backup_gate=gate))
                continue
            manifest_reports.append(_report_for_plan(
                plan, policy, dry_run=dry_run,
                status="dry_run" if dry_run else "planned",
                victims=plan.selection.victims, backup_gate=gate,
            ))
            if not dry_run:
                ready.append(plan)
        else:
            manifest_reports.append(_report_for_plan(
                plan, policy, dry_run=dry_run, status=plan.status, backup_gate=gate))

    # The manifest is the durable victim list and is written BEFORE the first
    # mutation.  In dry-run it is the plan itself; in apply mode the per-store
    # delete follows it.
    write_manifest(manifest_path, manifest_reports, policy=policy, now=now, dry_run=dry_run)

    reports: list[StoreReport] = manifest_reports
    if ready:
        applied = {report.store: report
                   for report in (apply_store_plan(plan, policy, now=now) for plan in ready)}
        reports = [applied.get(report.store, report) for report in manifest_reports]
        reports = [replace(report, backup_gate=gates.get(report.store, report.backup_gate))
                   for report in reports]
        append_manifest(manifest_path, [
            f"# executed: {report.store} status={report.status} "
            f"selected={report.rows_selected} deleted={report.rows_deleted} "
            f"refused={report.rows_refused} "
            f"estimate_bytes={report.reclaimed_bytes_estimate}" for report in reports
            if report.store in applied
        ])
        append_manifest(manifest_path, [
            f"# unlisted deletion: {report.store} {session_id}"
            for report in reports if report.store in applied
            for session_id in report.unlisted_deleted_ids
        ])

    receipt = build_receipt(reports, policy, now=time.time(), started=started,
                            dry_run=dry_run, kill_switch=False)
    receipt["manifest_path"] = str(manifest_path)
    receipt["receipt_path"] = str(receipt_path)
    write_receipt(receipt_path, receipt)
    _log_receipt(receipt)
    return receipt


__all__ = [
    "DEFAULT_KEEP_SOURCES",
    "DEFAULT_MAX_STORE_BYTES",
    "DEFAULT_MAX_VICTIMS_PER_STORE",
    "DEFAULT_MIN_AGE_DAYS",
    "DEFAULT_PROFILE_BACKUP_MAX_AGE_HOURS",
    "DEFAULT_PROFILE_BACKUP_PATHS",
    "DEFAULT_STORE_RETENTION_DAYS",
    "KILL_SWITCH_ENV",
    "BackupGateResult",
    "Classification",
    "Selection",
    "SessionRow",
    "SessionStorePolicy",
    "StoreBackupGatePolicy",
    "StoreLimits",
    "StoreOverride",
    "StorePlan",
    "StoreReport",
    "StoreSizes",
    "StoreTarget",
    "append_manifest",
    "apply_store_plan",
    "build_receipt",
    "classify_sessions",
    "default_paths",
    "discover_stores",
    "format_receipt",
    "kill_switch_active",
    "load_session_rows",
    "measure_sizes",
    "plan_store",
    "policy_from_config",
    "policy_line",
    "profile_backup_gate",
    "readiness",
    "receipt_summary_line",
    "root_backup_gate",
    "run_session_store_retention",
    "select_victims",
    "store_backup_gate",
    "store_limits",
    "store_retention_days",
    "write_manifest",
    "write_receipt",
]
