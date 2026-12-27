"""Settled admission rows past ``sessions.admission_retention_days`` are pruned with their stored
results (mark-based clock, bounded batches): recent rows, unsettled rows and ``steering`` results
survive, a short retention that would cut inside the exact-retry horizon is refused, and a drained
store does reads only.

Mirrors ``test_settled_result_compaction.py`` (same fake clock on the module's ``time``).
"""
import json
from types import SimpleNamespace

import pytest

from gateway.session_results import retain_result
from persistence.authority.vocabulary import RETRY_HORIZON_S
from persistence.conversation.sessions import NewSession
from persistence.sqlite.authority._admission_store import admit_session_input, claim_session_input
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.sessions import get_session
from persistence.sqlite.conversation._store.terminal import RESULT_PREFIX
from persistence.sqlite.housekeeping import _admission_retention
from tests.persistence_sqlite.authority._support import counted_transactions

T0, DAY = 1_800_000_000.0, 86400.0


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=T0)
    monkeypatch.setattr(_admission_retention, "time", SimpleNamespace(time=lambda: clock.now))
    return clock


@pytest.fixture
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture
def owner(store):
    holder = store.holder()
    return holder, begin_runtime_epoch(holder, instance_id="owner")


def _args(sid, request):
    return dict(principal_id="api", session_id=sid, request_id=request, payload={"text": f"ask {request}"})


def _admit(store, holder, epoch, sid, request):
    if get_session(holder, sid) is None:
        store.sessions.create(NewSession(session_id=sid, source="api_server"))
    admit_session_input(holder, epoch=epoch, **_args(sid, request))
    return claim_session_input(holder, epoch=epoch, session_id=sid)


def _settle(store, holder, epoch, sid, request):
    reply = f"reply to {request}"
    retain_result(store, epoch=epoch, row=(row := _admit(store, holder, epoch, sid, request)), result={
        "result": {"final_response": reply, "completed": True, "messages": [
            {"role": "user", "content": f"ask {request}"}, {"role": "assistant", "content": reply}]},
        "usage": {"input_tokens": 7, "output_tokens": 3}, "session_usage": {"input_tokens": 70}})
    return row["admission_id"]


def _row(store, admission_id):
    with store.holder()._read_ctx() as conn:
        return conn.execute("SELECT seq FROM session_admissions WHERE admission_id=?", (admission_id,)).fetchone()


def _stored(store, admission_id):
    return store.state_meta.get(RESULT_PREFIX + admission_id)


def _prune(store, retention_days=30, **bounds):
    if not bounds:
        return store.maintenance.prune_settled_admissions(retention_days)
    return store.holder()._execute_write(
        lambda conn: _admission_retention.prune_settled_admissions(conn, retention_days, **bounds))


def _assert_drained(store, clock):
    clock.now += 60
    with counted_transactions(store.holder()) as counts:
        assert store.maintenance.prune_settled_admissions(30) == 0
    assert counts == {"write": 0, "read": 1}


def test_settled_rows_age_from_the_first_mark_and_prune_with_their_stored_results(store, owner, clock):
    holder, epoch = owner
    older = _settle(store, holder, epoch, "live", "r1")
    assert _stored(store, older) is not None
    # The first pass records the mark and prunes nothing: nothing is past the window yet.
    assert store.maintenance.prune_settled_admissions(30) == 0
    assert _row(store, older) is not None and _stored(store, older) is not None
    late = _settle(store, holder, epoch, "live", "late")  # settled after the first mark
    clock.now = T0 + 30 * DAY + 1
    assert store.maintenance.prune_settled_admissions(30) == 1
    assert _row(store, older) is None and _stored(store, older) is None
    assert _row(store, late) is not None and _stored(store, late) is not None, "settled after the aged mark: kept"
    # The late row ages from the mark that first saw it settled.
    clock.now = T0 + 59 * DAY
    assert store.maintenance.prune_settled_admissions(30) == 0
    clock.now = T0 + 61 * DAY
    assert store.maintenance.prune_settled_admissions(30) == 1
    assert _row(store, late) is None and _stored(store, late) is None
    _assert_drained(store, clock)


def test_unsettled_and_steering_rows_are_never_pruned(store, owner, clock):
    holder, epoch = owner
    done = _settle(store, holder, epoch, "live", "r1")
    unknown = _admit(store, holder, epoch, "held", "u1")
    holder._execute_write(lambda conn: conn.execute(
        "UPDATE session_admissions SET status='unknown' WHERE admission_id=?", (unknown["admission_id"],)))
    steering = _settle(store, holder, epoch, "live", "s1")
    holder._execute_write(lambda conn: conn.execute(
        "UPDATE session_admissions SET outcome='steering' WHERE admission_id=?", (steering,)))
    assert store.maintenance.prune_settled_admissions(30) == 0
    clock.now = T0 + 30 * DAY + 1
    assert store.maintenance.prune_settled_admissions(30) == 1
    assert _row(store, done) is None
    assert _row(store, unknown["admission_id"]) is not None
    assert _row(store, steering) is not None and _stored(store, steering) is not None
    # Past the window the unknown and steering rows still stand: only a settled terminal row ages out.
    clock.now = T0 + 120 * DAY
    assert store.maintenance.prune_settled_admissions(30) == 0
    assert _row(store, unknown["admission_id"]) is not None and _row(store, steering) is not None


@pytest.mark.parametrize("retention", [0, None, 7, -30, True])
def test_disabled_or_horizon_short_retention_prunes_nothing(store, owner, clock, retention):
    holder, epoch = owner
    done = _settle(store, holder, epoch, "live", "r1")
    clock.now = T0 + RETRY_HORIZON_S + 1
    assert store.maintenance.prune_settled_admissions(retention) == 0
    assert _row(store, done) is not None and _stored(store, done) is not None
    # The first legal window is 8 days (RETRY_HORIZON_S + 1): a mark today, then a mark 8 days old.
    assert store.maintenance.prune_settled_admissions(8) == 0  # records the mark at RETRY_HORIZON_S + 1
    clock.now = T0 + RETRY_HORIZON_S + 1 + 8 * DAY + 1
    assert store.maintenance.prune_settled_admissions(8) == 1
    assert _row(store, done) is None


def test_a_pass_is_bounded_and_drains_in_batches(store, owner, clock):
    holder, epoch = owner
    ids = [_settle(store, holder, epoch, "live", f"r{n}") for n in range(5)]
    assert store.maintenance.prune_settled_admissions(30) == 0  # the first mark at T0
    clock.now = T0 + 30 * DAY + 1
    passes = [_prune(store, max_rows=2), _prune(store, max_rows=2), _prune(store, max_rows=2)]
    assert passes == [2, 2, 1]
    assert all(_row(store, aid) is None and _stored(store, aid) is None for aid in ids)
    _assert_drained(store, clock)
    state = json.loads(store.state_meta.get(_admission_retention.STATE_KEY))
    assert state["waiting"] == {} and len(state["marks"]) >= 2

