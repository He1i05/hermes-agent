"""Kanban explain payload — the board's answer to "why is this card here?".

One **derived** object per task (never stored, never a second copy of the budget):
failure class and its evidence, retry budget, cooldown, owner-loss reason, the
blocking children, and the abandon plan with its refusal reasons. The plan is
computed by the SAME function the ``abandon`` verb uses
(:func:`hermes_cli.kanban_failure_class.blocking_class` over the same rows), so the
badge and the gate cannot disagree.

Cost contract: :func:`board_explain` is a bulk loader — the board's tasks plus one
``task_runs`` query plus one ``task_links`` query, regardless of board size (the
shape ``plugin_api._compute_task_diagnostics`` already uses). The inverted
``dependents`` map the fan-in walk needs is built ONCE per read (``O(tasks +
edges)``, not per card), and the finished payload is memoized for its current
*payload event window* — the newest ``task_events`` row whose kind can change a
payload (:func:`_graph_event_id`; heartbeats, comments and attachments cannot),
so a board that re-reads faster than it changes pays two bulk queries instead of
~4,000 run classifications, and a heartbeat never invalidates a payload it
cannot change. See :func:`board_explain`.

Read-only: nothing here writes to the board.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections import OrderedDict
from typing import Any, Iterable, Optional

from hermes_cli import kanban_failure_class as fc


def _row_get(row: Any, col: str, default: Any = None) -> Any:
    return fc._row_get(row, col, default)


def _kanban_cfg(explicit: Optional[dict] = None) -> dict:
    """The ``kanban`` config section, best-effort (a broken config never 500s a board)."""
    if isinstance(explicit, dict):
        return explicit
    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
        section = cfg.get("kanban") if isinstance(cfg, dict) else None
        return section if isinstance(section, dict) else {}
    except Exception:  # health: allow BLE001 -- a broken config must never 500 a board read
        return {}


# --- bulk loaders ------------------------------------------------------------

def _placeholders(ids: list[str]) -> str:
    return ",".join("?" for _ in ids)


def _load_tasks(conn, ids: Iterable[str]) -> dict[str, dict]:
    ordered = [i for i in dict.fromkeys(ids) if i]
    if not ordered:
        return {}
    out: dict[str, dict] = {}
    for row in conn.execute(
        f"SELECT * FROM tasks WHERE id IN ({_placeholders(ordered)})", tuple(ordered)
    ).fetchall():
        out[row["id"]] = dict(row)
    return out


def _load_runs(conn, ids: Iterable[str]) -> dict[str, list]:
    ordered = [i for i in dict.fromkeys(ids) if i]
    if not ordered:
        return {}
    out: dict[str, list] = {tid: [] for tid in ordered}
    for row in conn.execute(
        f"SELECT * FROM task_runs WHERE task_id IN ({_placeholders(ordered)}) "
        "AND ended_at IS NOT NULL ORDER BY ended_at DESC, id DESC",
        tuple(ordered),
    ).fetchall():
        out.setdefault(row["task_id"], []).append(row)
    return out


def _load_children(conn, ids: Iterable[str]) -> dict[str, list[dict]]:
    """``{root_id: [{id, status}, ...]}`` for the fan-in direction only.

    ``task_links.parent_id`` holds the fan-out child and ``child_id`` the root
    (``decompose_triage_task`` links ``_link(conn, cid, root)``), so the subtree is
    ``WHERE child_id = <root>``. Archived children are included: their status is
    what makes them ``already_terminal`` for the plan.
    """
    ordered = [i for i in dict.fromkeys(ids) if i]
    if not ordered:
        return {}
    out: dict[str, list[dict]] = {tid: [] for tid in ordered}
    for row in conn.execute(
        f"SELECT l.child_id AS root_id, l.parent_id AS child_id, t.status AS status "
        f"FROM task_links l JOIN tasks t ON t.id = l.parent_id "
        f"WHERE l.child_id IN ({_placeholders(ordered)}) ORDER BY l.parent_id",
        tuple(ordered),
    ).fetchall():
        out.setdefault(row["root_id"], []).append(
            {"id": row["child_id"], "status": row["status"]}
        )
    return out


# --- plan (shared with the verb) --------------------------------------------

def abandon_plan(
    root_id: str,
    *,
    tasks: dict[str, dict],
    runs: dict[str, list],
    children: dict[str, list[dict]],
    now: Optional[int] = None,
) -> dict:
    """The abandon plan for ``root_id``: scope, left-in-place, refusal reasons.

    Pure function over the bulk rows (:mod:`hermes_cli.kanban_db.abandon_task`
    builds the same three maps and applies exactly this plan), so
    ``explain.abandon`` and the verb's decision are one computation.

    Refusal reasons are exhaustive — the UI can show a disabled button with a
    reason instead of a 409 the operator has to decode.
    """
    now = int(now if now is not None else time.time())
    root_row = tasks.get(root_id) or {}
    root_status = root_row.get("status") or "missing"
    blocked_by: list[str] = []
    scope: list[str] = []
    left_in_place: list[str] = []
    already_terminal: list[str] = []

    if root_status == "missing":
        blocked_by.append("unknown_root")
    elif root_status == "archived":
        blocked_by.append("already_archived")
    if root_status == "running":
        blocked_by.append("root_running")
    if root_status == "review":
        blocked_by.append("root_review")

    # The card being abandoned is classified TOO. The descendant walk cannot see
    # the root's own booking, and "operator buries a genuine failure under a
    # host-flavoured reason" (D3's first failure mode) is exactly a root — or a
    # leaf, which is its own root — whose own latest booking is card-class.
    #
    # Pinned choice for the ambiguous case (stated so it cannot drift): a root
    # with NO booking at all is allowed, because a pure fan-in root has never run
    # and there is no failure of its own to bury; a root whose newest booking
    # exists but does not classify is refused (``unclassified_root``), because an
    # unreadable failure is not evidence that the host caused it. Fail closed on
    # evidence, not on absence of evidence.
    root_booking = _first_booking(runs.get(root_id, []))
    root_failure_class = fc.classify_run(root_booking) if root_booking is not None else None
    if root_failure_class == fc.FAILURE_CARD:
        blocked_by.append(f"card_class_root:{root_id}")
    elif root_booking is not None and root_failure_class is None:
        blocked_by.append(f"unclassified_root:{root_id}")

    # Transitive walk in the fan-in direction, bounded (kanban_failure_class).
    seen: set[str] = {root_id}
    frontier = [root_id]
    descendants: list[dict] = []
    for _ in range(8):
        nxt: list[str] = []
        for node in frontier:
            for child in children.get(node, []):
                cid = child["id"]
                if cid in seen:
                    continue
                seen.add(cid)
                descendants.append(child)
                nxt.append(cid)
        if not nxt:
            break
        frontier = nxt

    for child in descendants:
        cid, status = child["id"], child.get("status") or "missing"
        if status in fc.TERMINAL_STATUSES:
            already_terminal.append(cid)
            continue
        if status == "running":
            blocked_by.append(f"running_descendant:{cid}")
            continue
        if status == "review":
            blocked_by.append(f"review_descendant:{cid}")
            continue
        klass = fc.classify_run(_first_booking(runs.get(cid, [])))
        if klass == fc.FAILURE_INFRA:
            scope.append(cid)
        elif klass == fc.FAILURE_CARD:
            blocked_by.append(f"card_class_descendant:{cid}")
        else:
            blocked_by.append(f"unclassified_descendant:{cid}")

    return {
        "eligible": not blocked_by,
        "root": root_id,
        "root_status": root_status,
        # The root's OWN classification (None when it never booked a failure), so
        # the manifest and the drawer can state why the root itself is closable.
        "root_failure_class": root_failure_class,
        "scope": scope,
        "left_in_place": left_in_place,
        "already_terminal": already_terminal,
        "blocked_by": blocked_by,
        "command": f"hermes kanban abandon {root_id} --reason '<why>'",
        "decided_at": now,
        # The classified descendant list, so the verb can compute a FORCED scope
        # without parsing the refusal strings back into ids.
        "descendants": [
            {
                "id": child["id"],
                "status": child.get("status") or "missing",
                "failure_class": fc.classify_run(_first_booking(runs.get(child["id"], []))),
            }
            for child in descendants
        ],
    }


def _first_booking(rows: list):
    """Newest non-neutral, non-success run from an already-sorted run list."""
    for row in rows:
        outcome = _row_get(row, "outcome", None) or ""
        if outcome in fc.NEUTRAL_OUTCOMES:
            continue
        if outcome in fc.SUCCESS_OUTCOMES:
            return None
        return row
    return None


# --- cooldown (mirrors check_respawn_guard) ---------------------------------

def cooldown_seed(latest_run: Any, *, rl_cooldown: int) -> Optional[tuple]:
    """Everything about ``cooldown_state`` that does not depend on ``now``.

    ``(kind, window, ended_at)`` for a run that starts a cooldown, else ``None``
    (no run, no cooldown outcome, a disabled window, or a stamp with no end).
    Split out because it is the expensive half — it parses the run's metadata —
    while the clock half is arithmetic. A memo that replays a payload at a later
    ``now`` re-uses the seed instead of re-parsing JSON per card.
    """
    if latest_run is None:
        return None
    from hermes_cli import kanban_db_dispatch as kdd

    outcome = _row_get(latest_run, "outcome", None) or ""
    meta = fc._meta(latest_run)
    if outcome in ("spawn_failed", "crashed") and meta.get("infrastructure"):
        if rl_cooldown <= 0:
            return None
        kind = "infrastructure_cooldown"
        window = kdd._coerce_infrastructure_cooldown(
            meta.get("infrastructure_cooldown_seconds"), default=rl_cooldown
        )
    elif outcome == "rate_limited":
        if rl_cooldown <= 0:
            return None
        kind, window = "rate_limit_cooldown", rl_cooldown
    else:
        return None
    ended_at = _row_get(latest_run, "ended_at", None)
    if ended_at is None or window <= 0:
        return None
    return (kind, int(window), int(ended_at))


def cooldown_from_seed(seed: Optional[tuple], *, now: int) -> dict:
    """The clock half of :func:`cooldown_state`."""
    if seed is None:
        return {"kind": None, "until": None, "seconds_remaining": 0}
    kind, window, ended_at = seed
    until = ended_at + window
    remaining = max(0, until - int(now))
    if remaining <= 0:
        return {"kind": None, "until": until, "seconds_remaining": 0}
    return {"kind": kind, "until": until, "seconds_remaining": remaining}


def cooldown_state(
    latest_run: Any,
    *,
    now: int,
    rl_cooldown: int,
) -> dict:
    """``{kind, until, seconds_remaining}`` for the newest ended run.

    Mirrors ``kanban_db_dispatch.check_respawn_guard`` line for line: the same
    outcomes, the same ``rl_cooldown > 0`` precondition, and the same
    ``_coerce_infrastructure_cooldown`` clamp (60..3600, falling back to the
    rate-limit window) the guard applies to the run's stamped spacing. The board
    therefore cannot advertise a cooldown the guard is not applying. An elapsed
    cooldown reads as ``kind=None`` with ``seconds_remaining=0`` — never a stale
    negative number.
    """
    return cooldown_from_seed(cooldown_seed(latest_run, rl_cooldown=rl_cooldown), now=now)


# --- inverted dependents index (one per board read) --------------------------

# ``nearest_fan_in_root_from`` needs the inverse of the ``children`` map. Building
# that inversion inside the walk made a whole-board explain O(tasks x edges)
# (1,639 x ~2,000 dict ops per ``GET /board``); it is O(edges) once. The memo
# reuses one index across repeated reads inside a single payload event window
# (:func:`_graph_event_id`): every edge mutation (``link_tasks`` / ``unlink`` / the
# decomposer) appends ``linked`` / ``unlinked`` / ``decomposed``, none of which is
# inert, so the watermark moves on every graph change. The id tuple is stored
# alongside the index and compared exactly on lookup, so a filtered board read can
# never be served an index built for a different id set.
_DEPENDENTS_MEMO: OrderedDict[
    tuple[int, int, int], tuple[tuple[str, ...], dict[str, list[str]]]
] = OrderedDict()
_DEPENDENTS_MEMO_MAX = 8
_DEPENDENTS_MEMO_LOCK = threading.Lock()

# Event kinds that provably cannot change an explain payload. ``board_explain``
# reads only ``tasks.{status,max_retries,consecutive_failures}``, ended
# ``task_runs`` (``outcome`` / ``error`` / ``metadata`` / ``ended_at``),
# ``task_links`` and the ``kanban`` cfg. Each kind below writes nothing outside
# that set:
#   * ``heartbeat`` — ``last_heartbeat_at`` on ``tasks`` / ``task_runs`` only
#     plus the event row itself (``kanban_db_dispatch.heartbeat_worker``);
#   * ``commented`` — one ``task_comments`` row (``add_comment``);
#   * ``attached`` / ``attachment_removed`` — one ``task_attachments`` row.
# This is a DENYLIST on purpose: a kind added later is not listed, so it moves the
# watermark and the memo recomputes. An allowlist would silently go stale the day
# someone introduces an explain-relevant event. (Boards carry a handful of legacy
# ``comment`` rows with no writer in this tree; that kind is deliberately NOT
# listed, so it stays conservative instead of being blessed as inert.)
_PAYLOAD_INERT_EVENT_KINDS = (
    "heartbeat",
    "commented",
    "attached",
    "attachment_removed",
)
# SQL literals, NOT placeholders: SQLite matches a partial index only when the query's
# WHERE clause is the index's WHERE clause expression-for-expression, and a bound
# parameter is never equal to a literal. ``idx_events_payload_watermark``
# (hermes_cli/kanban_db_connect.py) is built from this same tuple, so the two cannot
# drift; with it ``MAX(id)`` is the rightmost index entry instead of a walk over every
# trailing heartbeat row.
_INERT_KIND_LITERALS = ", ".join(
    "'" + kind.replace("'", "''") + "'" for kind in _PAYLOAD_INERT_EVENT_KINDS
)


def _graph_event_id(conn) -> Optional[int]:
    """The payload watermark: newest ``task_events`` row that can change a payload.

    ``MAX(id)`` over every kind except :data:`_PAYLOAD_INERT_EVENT_KINDS`.
    Heartbeats are ~64 % of this board's event history and more than 90 % of its
    recent traffic, and they cannot move a single field the payload reads, so
    carrying them in the watermark closed the memo window after every heartbeat —
    and the dashboard re-reads on the event push, which made every production read
    a cold one.

    ``None`` disables the memo (a caller with no event table still gets a correct
    per-read index; it just does not get reuse).

    The query spells the kinds as literals so it matches the partial index
    ``idx_events_payload_watermark``; ``MAX(id)`` is then one rightmost-leaf seek,
    never a scan of the heartbeat history (5 000 trailing heartbeats cost ~55 000
    SQLite VM steps without the index).
    """
    try:
        row = conn.execute(
            f"SELECT COALESCE(MAX(id), 0) AS m FROM task_events "
            f"WHERE kind NOT IN ({_INERT_KIND_LITERALS})"
        ).fetchone()
    except sqlite3.Error:
        return None
    if row is None:
        return None
    try:
        return int(_row_get(row, "m", 0))
    except (TypeError, ValueError):
        return None


def _dependents_index(conn, children: dict[str, list[dict]]) -> dict[str, list[str]]:
    """The inverted dependents index for ``children``, memoized per event window."""
    ordered = tuple(children.keys())
    event_id = _graph_event_id(conn)
    key: Optional[tuple[int, int, int]] = None
    if event_id is not None:
        key = (event_id, len(ordered), hash(ordered))
        with _DEPENDENTS_MEMO_LOCK:
            hit = _DEPENDENTS_MEMO.get(key)
            if hit is not None and hit[0] == ordered:
                _DEPENDENTS_MEMO.move_to_end(key)
                return hit[1]
    index = fc.build_dependents_index(children)
    if key is not None:
        with _DEPENDENTS_MEMO_LOCK:
            _DEPENDENTS_MEMO[key] = (ordered, index)
            _DEPENDENTS_MEMO.move_to_end(key)
            while len(_DEPENDENTS_MEMO) > _DEPENDENTS_MEMO_MAX:
                _DEPENDENTS_MEMO.popitem(last=False)
    return index


def _reset_dependents_memo() -> None:
    """Drop the memo (tests, and any caller that mutates the graph out-of-band)."""
    with _DEPENDENTS_MEMO_LOCK:
        _DEPENDENTS_MEMO.clear()


# --- per-task payload memo (one payload event window) ------------------------
#
# The index above removes the quadratic term; what remains is linear but still
# ~1.2 s on a 1,600-card board (4,100 closed runs to classify, JSON to parse).
# A board tab re-reads faster than the board changes, so the per-task payload is
# memoized for the payload's current event window.
#
# The watermark is :func:`_graph_event_id` — ``MAX(task_events.id)`` over the kinds
# that can change a payload — and it is queried on THIS connection on every call.
# That is the mechanism production relies on: ``plugin_api._board_conn`` ->
# ``kanban_db_connect.connect()`` opens a fresh connection per request, so each
# read re-reads the watermark and sees every commit that appended a relevant
# event, whoever wrote it and on which connection.
#
# ``PRAGMA data_version`` is NOT usable here, and the earlier revision of this
# memo was wrong to claim it: a fresh connection reads the same ``data_version``
# before and after another connection's commit (only a connection already open
# across the commit sees the bump), so it can never invalidate a per-request read.
# It is gone from the key rather than kept as decoration.
#
# Contract, and its one residual: every steady-state writer that moves
# ``tasks.status`` / ``consecutive_failures`` / ``max_retries``, closes a
# ``task_runs`` row, or changes ``task_links`` appends a non-inert event in the
# same transaction (audited: all ``_end_run`` callers append one;
# ``link_tasks`` / ``unlink_tasks`` / the decomposer append their own). The
# residual is a write that appends NO ``task_events`` row at all —
# ``_clear_failure_counter`` (``kanban_db.py``) resets ``consecutive_failures`` in
# its own txn after the ``completed`` / ``reclaimed`` event has already landed —
# plus out-of-band SQL. Such a write can leave the memo one window stale (until
# the next relevant event, seconds away on a live board); ``_reset_explain_memo()``
# is the escape hatch for a caller that performs one deliberately.
#
# The rest of the key:
#   * the exact ``ids`` tuple — a filtered read never sees a whole-board payload;
#   * the ``kanban`` cfg digest — retry_budget is computed from it;
#   * ``rl_cooldown`` — the stored cooldown seed is computed from it.
# ``cooldown``, ``abandon.decided_at`` and ``computed_at`` carry the read's clock,
# so they are the only fields recomputed on a hit; every other field is a pure
# function of the rows.
_EXPLAIN_MEMO: OrderedDict[
    tuple, tuple[tuple[str, ...], dict[str, tuple[dict, Any]]]
] = OrderedDict()
_EXPLAIN_MEMO_MAX = 2
_EXPLAIN_MEMO_LOCK = threading.Lock()


def _memo_key(conn, ids: list[str], cfg: dict, rl_cooldown: int) -> Optional[tuple]:
    """The payload event-window key for a whole-board read, or ``None`` to skip."""
    event_id = _graph_event_id(conn)
    if event_id is None:
        return None
    try:
        cfg_digest = repr(sorted((cfg or {}).items()))
    except (AttributeError, TypeError, ValueError):
        return None
    return (event_id, len(ids), hash(tuple(ids)), cfg_digest, int(rl_cooldown))


def _reset_explain_memo() -> None:
    """Drop the payload memo (tests; also safe to call when in doubt)."""
    with _EXPLAIN_MEMO_LOCK:
        _EXPLAIN_MEMO.clear()


# --- the payload -------------------------------------------------------------

# "cooldown input not supplied by the caller" — distinct from a supplied ``None``,
# which means "this card has no cooldown". Kept as a sentinel so a bulk caller can
# hand over an already-computed seed (including ``None``) without it being redone.
_COOLDOWN_INPUT_UNSET = object()


def _explain_for(
    task_id: str,
    *,
    tasks: dict[str, dict],
    runs: dict[str, list],
    children: dict[str, list[dict]],
    kanban_cfg: dict,
    now: int,
    dependents: Optional[dict[str, list[str]]] = None,
    rl_cooldown: Optional[int] = None,
    cooldown_input: Any = _COOLDOWN_INPUT_UNSET,
) -> dict:
    row = tasks.get(task_id) or {}
    task_runs = runs.get(task_id, [])
    latest_run = task_runs[0] if task_runs else None
    booking = _first_booking(task_runs)
    klass = fc.classify_run(booking) if booking is not None else None
    evidence = None
    if booking is not None:
        meta = fc._meta(booking)
        error = (
            _row_get(booking, "error", None)
            or _text(meta.get("worker_output"))
        )
        source = None
        if meta.get("infrastructure") or any(
                meta.get(k) for k in ("protocol_violation", "work_present", "terminal_provider")):
            source = "run_metadata"
        elif fc.classify_error_text(error) is not None:
            source = "error_text"
        evidence = {
            "run_id": _row_get(booking, "id", None),
            "at": _row_get(booking, "ended_at", None),
            "error": _text(error)[:500] or None,
            "source": source,
        }

    limit, limit_source = _resolve_failure_limit(row.get("max_retries"), kanban_cfg)
    used = int(row.get("consecutive_failures") or 0)
    # ``infra_used`` is DERIVED from the run history, not from a stored counter: the
    # classifier's own design rejected a per-card infrastructure bound (it re-parked
    # innocent cards), so there is no counter to store — the runs are the source of
    # truth. Metadata stamps first (the landed booking path), text fallback for runs
    # booked before the classifier existed, so the count can never disagree with
    # ``failure_class``.
    infra_used = sum(1 for run in task_runs if fc.classify_run(run) == fc.FAILURE_INFRA)
    infra_limit = _resolve_infra_limit(kanban_cfg)
    retry_budget = {
        "used": used,
        "limit": limit,
        "remaining": max(0, limit - used),
        "limit_source": limit_source,
        "infra_used": infra_used,
        "infra_limit": infra_limit,
        "infra_remaining": max(0, infra_limit - infra_used),
        # The landed classifier retries a host-caused death SPACED and forever, by
        # design: it never parks a card the host killed. The allowance is shown so an
        # operator can see a host that keeps eating the same card, not enforced.
        "infra_enforced": False,
    }

    owner_loss = None
    if klass == fc.FAILURE_INFRA and booking is not None:
        meta = fc._meta(booking)
        raw = _text(meta.get("worker_output")) or _text(_row_get(booking, "error", None))
        variant = fc.host_loss_variant(raw) or "owner_refused_other"
        owner_loss = {
            "variant": variant,
            "text": fc.OWNER_LOSS_TEXT.get(variant, "the host caused this failure"),
            "run_id": _row_get(booking, "id", None),
            "at": _row_get(booking, "ended_at", None),
        }

    blocking_children = []
    for child in children.get(task_id, []):
        if child.get("status") in fc.TERMINAL_STATUSES:
            continue
        blocking_children.append({
            "id": child["id"],
            "status": child.get("status"),
            "failure_class": fc.classify_run(_first_booking(runs.get(child["id"], []))),
        })

    root = fc.nearest_fan_in_root_from(
        task_id, children=children, dependents=dependents,
    )
    plan = abandon_plan(
        root or task_id, tasks=tasks, runs=runs, children=children, now=now,
    )

    return {
        "failure_class": klass,
        "failure_evidence": evidence,
        "retry_budget": retry_budget,
        "cooldown": cooldown_from_seed(
            # None is a legitimate seed (no cooldown), so the "already computed"
            # case needs its own sentinel — otherwise a run-less/uncooled card
            # re-parses its metadata after the caller already did.
            cooldown_seed(
                latest_run,
                rl_cooldown=_rl_cooldown() if rl_cooldown is None else rl_cooldown,
            ) if cooldown_input is _COOLDOWN_INPUT_UNSET else cooldown_input,
            now=now,
        ),
        "owner_loss": owner_loss,
        "blocking_children": blocking_children,
        "abandon": plan,
        "classifier": {
            # Fail-closed contract: when the landed predicate is absent every
            # failure_class is None and nothing is abandonable, and this flag says why.
            "deployed": fc.classifier_deployed(),
            "predicate": "kanban_db_dispatch._host_loss_class (landed 56683f8fe2)",
        },
        "computed_at": now,
    }


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _resolve_failure_limit(task_max_retries: Any, kanban_cfg: dict) -> tuple[int, str]:
    from hermes_cli import kanban_db as kb

    return kb.resolve_failure_limit(task_max_retries, kanban_cfg)


def _resolve_infra_limit(kanban_cfg: dict) -> int:
    """``kanban.infrastructure_retry_limit`` (default 5) — INFORMATIONAL only.

    The landed classifier deliberately enforces no per-card bound (a bound re-parked
    cards the host — not the card — had killed), so this number never blocks a card.
    It is the threshold at which the board starts telling the operator that the host
    keeps eating this card. ``retry_budget.infra_enforced`` is always ``False``.
    """
    raw = (kanban_cfg or {}).get("infrastructure_retry_limit")
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 5


def _rl_cooldown() -> int:
    from hermes_cli import kanban_db as kb

    return kb._resolve_rate_limit_cooldown_seconds()


def task_explain(conn, task, *, kanban_cfg: Optional[dict] = None,
                 now: Optional[int] = None) -> dict:
    """The §4 payload for one task (``task`` = a ``Task`` or a row/dict)."""
    task_id = _row_get(task, "id", None)
    cfg = _kanban_cfg(kanban_cfg)
    now_ts = int(now if now is not None else time.time())
    ids = [task_id] if task_id else []
    if task_id:
        root = fc.nearest_fan_in_root(conn, task_id)
        if root:
            ids.append(root)
            ids.extend(fc.subtree_ids(conn, root))
        ids.extend(fc.fan_in_children(conn, task_id))
    tasks = _load_tasks(conn, ids)
    # The caller's object is authoritative for the task itself (it may carry a
    # freshly computed status the row set does not, e.g. an in-flight txn view).
    if task_id and task_id not in tasks:
        tasks[task_id] = dict(task) if isinstance(task, dict) else {
            k: _row_get(task, k) for k in ("id", "status", "max_retries", "consecutive_failures")
        }
    return _explain_for(
        task_id, tasks=tasks, runs=_load_runs(conn, ids),
        children=_load_children(conn, ids), kanban_cfg=cfg, now=now_ts,
    )


def board_explain(conn, tasks: Iterable[Any], *, kanban_cfg: Optional[dict] = None,
                  now: Optional[int] = None) -> dict[str, dict]:
    """``{task_id: explain}`` for a whole board in three queries (see module doc).

    One inverted ``dependents`` index serves the whole read (O(N+E) instead of
    O(NxE)), and the finished payload is memoized for its current payload event
    window — a board tab re-reads faster than the board changes, so the second
    read inside a window is a dict copy plus the three time-dependent fields.
    """
    rows = list(tasks)
    ids = [_row_get(t, "id", None) for t in rows]
    ids = [i for i in ids if i]
    cfg = _kanban_cfg(kanban_cfg)
    now_ts = int(now if now is not None else time.time())
    rl_cooldown = _rl_cooldown()

    key = _memo_key(conn, ids, cfg, rl_cooldown)
    cached = None
    if key is not None:
        with _EXPLAIN_MEMO_LOCK:
            hit = _EXPLAIN_MEMO.get(key)
            if hit is not None and hit[0] == tuple(ids):
                _EXPLAIN_MEMO.move_to_end(key)
                cached = hit[1]
    if cached is not None:
        return {
            tid: _replay(payload, seed, now=now_ts)
            for tid, (payload, seed) in cached.items()
        }

    task_map = _load_tasks(conn, ids)
    runs = _load_runs(conn, ids)
    children = _load_children(conn, ids)
    # One inversion for the whole board read (was one per task: O(N x E)).
    dependents = _dependents_index(conn, children)
    out: dict[str, dict] = {}
    seeds: dict[str, Optional[tuple]] = {}
    for tid in ids:
        latest_run = (runs.get(tid) or [None])[0]
        seed = cooldown_seed(latest_run, rl_cooldown=rl_cooldown)
        seeds[tid] = seed
        out[tid] = _explain_for(
            tid, tasks=task_map, runs=runs, children=children, kanban_cfg=cfg,
            now=now_ts, dependents=dependents, rl_cooldown=rl_cooldown,
            cooldown_input=seed,
        )
    if key is not None:
        entry = {tid: (out[tid], seeds[tid]) for tid in ids}
        with _EXPLAIN_MEMO_LOCK:
            _EXPLAIN_MEMO[key] = (tuple(ids), entry)
            _EXPLAIN_MEMO.move_to_end(key)
            while len(_EXPLAIN_MEMO) > _EXPLAIN_MEMO_MAX:
                _EXPLAIN_MEMO.popitem(last=False)
    return out


def _replay(payload: dict, seed: Optional[tuple], *, now: int) -> dict:
    """A memo hit: the stored payload with its time-dependent fields re-derived.

    Three fields carry the read's clock — ``cooldown``, ``abandon.decided_at``
    and ``computed_at`` — so they are the only ones recomputed. Everything else
    is a pure function of the rows.

    ``dict(payload)`` keeps the fill-time key order, so a replayed payload is
    byte-identical to a freshly computed one. Nested values are shared with the
    memo entry except ``abandon``, which is shallow-copied to restamp
    ``decided_at`` (mutating the memo's copy would leak one read's clock into
    the next). Treat an explain payload as read-only. ``rl_cooldown`` is part of
    the memo key, so the stored cooldown seed stays valid for every hit.
    """
    out = dict(payload)
    out["cooldown"] = cooldown_from_seed(seed, now=now)
    abandon = out.get("abandon")
    if isinstance(abandon, dict):
        out["abandon"] = {**abandon, "decided_at": now}
    out["computed_at"] = now
    return out
