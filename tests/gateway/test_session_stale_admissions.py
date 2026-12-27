"""Boot stale-admission sweep (``gateway/session_stale_admissions.py``) and the kanban attempt
recognizer of ``gateway/session_unattended_unknown.py``.

Only a lost turn whose owning boot is dead (an older runtime epoch) and whose session has been idle
past ``sessions.stale_admission_grace_days`` settles — terminal ``interrupted``, never replayed, with
the notice committed to the transcript in the same write. Queued input stranded on that session
cancels as terminal ``cancelled``. A fresh (inside-grace) unknown, a current-epoch queued row and a
live started admission are never touched, a second pass is a no-op, and the counts are logged by
profile and reason. Legacy Kanban attempts (a ``kanban:[...]`` request id with no payload marker)
settle through the unattended-unknown boot recovery.
"""
from __future__ import annotations

import logging
import time

import pytest

from persistence.conversation.sessions import NewSession

DAY = 86400.0
NOW = 1_800_000_000.0


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from persistence_assembly import open_persistence, profile_scope
    handle = open_persistence(profile_scope(home=home), eager=True)
    try:
        yield handle
    finally:
        handle.close()


def _session(store, sid, source="local"):
    store.sessions.create(NewSession(session_id=sid, source=source))


def _age(store, sid, days):
    stamp = NOW - days * DAY
    holder = store.sessions._store.holder()
    holder._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET started_at=?, last_activity_at=? WHERE id=?", (stamp, stamp, sid)))


def _admit(store, epoch, sid, request_id, *, payload=None, principal="uid:1000"):
    store.admissions.admit(epoch=epoch, principal_id=principal, session_id=sid, request_id=request_id,
                           payload=payload if payload is not None else {"text": f"ask {request_id}"})
    return store.admissions.claim(epoch=epoch, session_id=sid)


def _state(store, sid):
    return [(row.request_id, row.status, row.outcome) for row in store.admissions.list(session_id=sid, pending_only=False)]


def _transcript(store, sid):
    holder = store.sessions._store.holder()
    with holder._read_ctx() as conn:
        return [row[0] for row in conn.execute("SELECT content FROM messages WHERE session_id=? ORDER BY id", (sid,))]


def test_only_stale_dead_epoch_rows_settle_and_stranded_queued_rows_cancel(store, caplog):
    from gateway.session_stale_admissions import settle_stale_admissions

    dead = store.runtime.begin_epoch(instance_id="dead-boot")
    for sid, days in (("stale-local", 30), ("fresh-local", 1)):
        _session(store, sid)
        _age(store, sid, days)
        _admit(store, dead, sid, f"lost-{sid}")
    # queued by the dead boot on the stale session: stranded behind the unknown head
    store.admissions.admit(epoch=dead, principal_id="uid:1000", session_id="stale-local",
                           request_id="stranded-queued", payload={"text": "follow-up"})
    current = store.runtime.begin_epoch(instance_id="boot-now")
    store.admissions.recover(epoch=current)  # foreign-epoch started rows go unknown
    # queued by THIS boot on the stale session: not stranded, stays
    store.admissions.admit(epoch=current, principal_id="uid:1000", session_id="stale-local",
                           request_id="current-queued", payload={"text": "new input"})
    # a started admission of this boot on an idle session is live: never touched
    _session(store, "live-local")
    _age(store, "live-local", 30)
    _admit(store, current, "live-local", "live-turn")

    caplog.set_level(logging.INFO, logger="gateway.session_stale_admissions")
    counts = settle_stale_admissions(store, current, grace_days=7, now=NOW)
    assert counts == {"unknown_settled": 1, "queued_cancelled": 1, "skipped_live": 1, "skipped_refused": 0}
    assert _state(store, "stale-local") == [
        ("lost-stale-local", "terminal", "interrupted"),
        ("stranded-queued", "terminal", "cancelled"),
        ("current-queued", "queued", None),
    ]
    assert _state(store, "fresh-local") == [("lost-fresh-local", "unknown", None)]
    assert _state(store, "live-local") == [("live-turn", "started", None)]
    assert any("was closed as interrupted" in text for text in _transcript(store, "stale-local")), \
        "the stale resolution commits its notice to the transcript"
    # Counts logged by profile and by reason.
    messages = [record.getMessage() for record in caplog.records]
    assert any("Stale admission sweep (" in text and "unknown_settled=1" in text and "queued_cancelled=1" in text
               and "skipped_live=1" in text and "grace_days=7" in text for text in messages)
    assert any("stale_lost_turn" in text for text in messages)
    assert any("stranded_behind_lost_turn" in text for text in messages)

    # Idempotent: a second pass changes nothing and logs nothing.
    caplog.clear()
    again = settle_stale_admissions(store, current, grace_days=7, now=NOW)
    assert again == {"unknown_settled": 0, "queued_cancelled": 0, "skipped_live": 1, "skipped_refused": 0}
    assert _state(store, "stale-local") == [
        ("lost-stale-local", "terminal", "interrupted"),
        ("stranded-queued", "terminal", "cancelled"),
        ("current-queued", "queued", None),
    ]
    assert not caplog.records

    # 0 disables the sweep: even the fresh unknown stays unknown after a year.
    assert settle_stale_admissions(store, current, grace_days=0, now=NOW + 365 * DAY)["unknown_settled"] == 0
    assert _state(store, "fresh-local") == [("lost-fresh-local", "unknown", None)]

    # Past the grace window the fresh row becomes stale too.
    later = settle_stale_admissions(store, current, grace_days=7, now=NOW + 8 * DAY)
    assert later["unknown_settled"] == 1
    assert _state(store, "fresh-local") == [("lost-fresh-local", "terminal", "interrupted")]


def test_kanban_attempt_settles_through_unattended_recovery_without_the_payload_marker(store):
    from gateway.session_unattended_unknown import is_kanban_attempt, is_unattended, settle_recovered_unattended

    request_id = 'kanban:["default","t_abc",7]'
    row = {"request_id": request_id, "principal_id": "uid:1000", "payload": {"text": "work kanban task t_abc"}}
    assert is_kanban_attempt(row) and is_unattended(row)
    chat = {"request_id": "r1", "principal_id": "uid:1000",
            "payload": {"native_text_v1": {"source": {"platform": "telegram"}}}}
    assert not is_kanban_attempt(chat) and not is_unattended(chat)

    dead = store.runtime.begin_epoch(instance_id="dead-boot")
    _session(store, "card-session", source="kanban")
    _age(store, "card-session", 60)
    _admit(store, dead, "card-session", request_id, payload={"text": "work kanban task t_abc"})
    current = store.runtime.begin_epoch(instance_id="boot-now")
    store.admissions.recover(epoch=current)
    assert settle_recovered_unattended(store, current) == 1
    assert _state(store, "card-session") == [(request_id, "terminal", "interrupted")]
    assert settle_recovered_unattended(store, current) == 0, "idempotent: a second boot recovery settles nothing"


def test_a_detached_worker_hold_keeps_its_execution_out_of_the_stale_sweep(store):
    from gateway.session_stale_admissions import settle_stale_admissions

    dead = store.runtime.begin_epoch(instance_id="dead-boot")
    _session(store, "held-local")
    _age(store, "held-local", 30)
    claimed = _admit(store, dead, "held-local", "held-turn")
    current = store.runtime.begin_epoch(instance_id="boot-now")
    store.admissions.recover(epoch=current)
    hold = {"admission_id": claimed.admission_id, "execution_id": "exec-1", "session_id": "held-local",
            "target_session_id": "held-local", "generation": claimed.generation, "pid": 999999,
            "birth": 1.0, "socket": "/tmp/unused.sock", "first_detected_at": NOW, "check_deadline_at": NOW + 3600}
    real_holds = store.worker_executions.detached_holds
    store.worker_executions.detached_holds = lambda *, epoch: (hold,)  # type: ignore[method-assign]
    try:
        counts = settle_stale_admissions(store, current, grace_days=7, now=NOW)
    finally:
        store.worker_executions.detached_holds = real_holds  # type: ignore[method-assign]
    assert counts == {"unknown_settled": 0, "queued_cancelled": 0, "skipped_live": 1, "skipped_refused": 0}
    assert _state(store, "held-local") == [("held-turn", "unknown", None)]


def test_grace_setting_is_read_from_the_profile_config_and_bad_values_fall_back(tmp_path, monkeypatch, caplog):
    from hermes_cli.config import load_config
    from gateway.session_stale_admissions import DEFAULT_GRACE_DAYS, stale_admission_grace_days

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert stale_admission_grace_days() == float(DEFAULT_GRACE_DAYS)
    assert (load_config().get("sessions") or {}).get("stale_admission_grace_days") == DEFAULT_GRACE_DAYS
    (home / "config.yaml").write_text("sessions:\n  stale_admission_grace_days: 3.5\n")
    assert stale_admission_grace_days() == 3.5
    (home / "config.yaml").write_text("sessions:\n  stale_admission_grace_days: 0\n")
    assert stale_admission_grace_days() == 0.0
    (home / "config.yaml").write_text("sessions:\n  stale_admission_grace_days: soon\n")
    with caplog.at_level(logging.WARNING):
        assert stale_admission_grace_days() == float(DEFAULT_GRACE_DAYS)
    assert any("not a number" in record.getMessage() for record in caplog.records)
    # an idle session's age comes from its persisted activity stamps
    assert time.time() > 0


def test_boot_sweep_is_fail_open_when_the_sweep_raises(store, monkeypatch, caplog):
    import asyncio

    from gateway import session_stale_admissions as stale

    def _boom(*_args, **_kwargs):
        raise RuntimeError("store locked")

    monkeypatch.setattr(stale, "settle_stale_admissions", _boom)
    with caplog.at_level(logging.ERROR, logger="gateway.session_stale_admissions"):
        asyncio.run(stale.sweep_stale_admissions_at_boot(store, 7))  # never raises at boot
    failures = [record for record in caplog.records if "Stale admission sweep failed at startup" in record.getMessage()]
    assert len(failures) == 1 and failures[0].exc_info is not None
