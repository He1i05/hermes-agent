"""``hermes sessions lost-completions``: detect async delegation completions whose delivery was
dropped without reaching their parent, reconcile one back to pending — the next delivery claim
remains the single-consumer fence, and a delivered row is never listed or reopened — or dismiss
lost rows so they stop warning without replaying anything."""
import argparse
import json
import sqlite3

import pytest

from persistence import DelegationId, SessionId
from persistence.authority.coordination import OwnerStamp


def _store(tmp_path):
    from persistence_assembly import open_persistence, profile_scope
    return open_persistence(profile_scope(home=tmp_path), eager=True)


def _dispatch(store, delegation_id, *, completed_at=1001.0):
    coord = store.coordination
    did = DelegationId(delegation_id)
    coord.record_delegation_dispatch(delegation_id=did, origin_session="route-1", origin_ui_session_id="ui-1",
                                     parent_session_id=SessionId("parent-1"), dispatched_at=1000.0,
                                     owner=OwnerStamp(pid=1, started_at=1), task={"goal": "g"}, origin_session_id="origin-1")
    if completed_at is not None:
        coord.record_delegation_completion(delegation_id=did, state="completed", completed_at=completed_at,
                                           event={"delegation_id": str(did), "status": "completed"},
                                           result={"status": "completed"})
    return did


def _lost_completion(store, delegation_id="d-lost", *, completed_at=1001.0):
    coord = store.coordination
    did = _dispatch(store, delegation_id, completed_at=completed_at)
    assert coord.claim_delivery(delegation_id=did, claim_id="c1")
    assert coord.drop_delivery(delegation_id=did, claim_id="c1")
    return did


_LEDGER_COLUMNS = ("state", "delivery_state", "delivered_at", "delivery_claim", "result_json", "event_json", "updated_at")


def _rows(tmp_path):
    """The raw ``async_delegations`` rows keyed by id: the stored bytes a read API would hide."""
    conn = sqlite3.connect(tmp_path / "state.db")
    try:
        rows = conn.execute("SELECT delegation_id, " + ", ".join(_LEDGER_COLUMNS)
                            + " FROM async_delegations").fetchall()
    finally:
        conn.close()
    return {row[0]: dict(zip(_LEDGER_COLUMNS, row[1:])) for row in rows}


@pytest.fixture
def parser():
    from hermes_cli import sessions_cmd
    from hermes_cli.subcommands.sessions import build_sessions_parser
    parser = argparse.ArgumentParser()
    build_sessions_parser(parser.add_subparsers(dest="command"), cmd_sessions=sessions_cmd.cmd_sessions)
    return parser


def _run(parser, *argv):
    args = parser.parse_args(["sessions", "lost-completions", *argv])
    return args.func(args)


def test_lost_completions_reports_and_reconciles_through_the_cli(tmp_path, monkeypatch, capsys, parser):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = _store(tmp_path)
    did = _lost_completion(store)
    delivered = _dispatch(store, "d-delivered")
    assert store.coordination.claim_delivery(delegation_id=delivered, claim_id="c1")
    assert store.coordination.complete_delivery(delegation_id=delivered, claim_id="c1")
    store.close()

    assert _run(parser, "--json") == 0
    report = json.loads(capsys.readouterr().out)
    assert [row["delegation_id"] for row in report] == [str(did)]
    assert (report[0]["state"], report[0]["origin_session"]) == ("completed", "route-1")

    assert _run(parser, "--json") == 0  # report is a read: the row stays lost
    assert [row["delegation_id"] for row in json.loads(capsys.readouterr().out)] == [str(did)]

    assert _run(parser, "--reconcile", str(did), "--json") == 0
    assert json.loads(capsys.readouterr().out) == {"reconciled": [str(did)], "refused": []}
    store = _store(tmp_path)
    try:
        row = store.coordination.get_delegation(delegation_id=did)
        assert (row.delivery_state.value, row.delivery_attempts) == ("pending", 0)
        assert store.coordination.list_lost_delegation_completions() == ()
    finally:
        store.close()

    # Reconciling again refuses the row (it is pending now: no second replay) and a delivered row is refused too.
    assert _run(parser, "--reconcile", str(did), "--reconcile", str(delivered), "--json") == 1
    assert json.loads(capsys.readouterr().out) == {"reconciled": [], "refused": [str(did), str(delivered)]}


def test_lost_completions_human_report_when_nothing_is_lost(tmp_path, monkeypatch, capsys, parser):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _store(tmp_path).close()  # an existing store with no lost row
    assert _run(parser) == 0
    assert capsys.readouterr().out.strip() == "No lost async delegation completions."


def test_lost_completions_dismisses_a_lost_row_and_keeps_its_payload(tmp_path, monkeypatch, capsys, parser):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = _store(tmp_path)
    did = _lost_completion(store)
    store.close()
    before = _rows(tmp_path)[str(did)]
    assert (before["state"], before["delivery_state"], before["delivered_at"]) == ("completed", "dropped", None)
    assert before["event_json"] is not None and before["result_json"] is not None

    assert _run(parser, "--dismiss", str(did), "--json") == 0
    assert json.loads(capsys.readouterr().out) == {"dismissed": [str(did)], "refused": []}

    store = _store(tmp_path)
    try:
        row = store.coordination.get_delegation(delegation_id=did)
        assert (row.state, row.delivery_state.value, row.result) == ("completed", "dismissed", {"status": "completed"})
        assert store.coordination.list_lost_delegation_completions() == ()
    finally:
        store.close()
    after = _rows(tmp_path)[str(did)]
    # Dismissing is an acknowledgement, not a delivery: the outcome and event bytes stay, delivered_at stays NULL.
    assert after["delivery_state"] == "dismissed" and after["delivered_at"] is None
    assert after["state"] == before["state"]
    assert (after["result_json"], after["event_json"]) == (before["result_json"], before["event_json"])

    # Dismissing the same row again refuses it and changes nothing.
    assert _run(parser, "--dismiss", str(did), "--json") == 1
    assert json.loads(capsys.readouterr().out) == {"dismissed": [], "refused": [str(did)]}
    assert _rows(tmp_path)[str(did)] == after


def test_lost_completions_refuses_a_delivered_running_or_pending_row(tmp_path, monkeypatch, capsys, parser):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = _store(tmp_path)
    delivered = _dispatch(store, "d-delivered")
    assert store.coordination.claim_delivery(delegation_id=delivered, claim_id="c1")
    assert store.coordination.complete_delivery(delegation_id=delivered, claim_id="c1")
    running = _dispatch(store, "d-running", completed_at=None)  # dispatched only: state running, no event
    pending = _dispatch(store, "d-pending")  # completed, still pending delivery
    store.close()
    before = _rows(tmp_path)
    requested = [str(delivered), str(running), str(pending), "d-missing"]

    assert _run(parser, *[arg for did in requested for arg in ("--dismiss", did)], "--json") == 1
    assert json.loads(capsys.readouterr().out) == {"dismissed": [], "refused": requested}
    assert _rows(tmp_path) == before


def test_lost_completions_dismiss_before_acknowledges_only_rows_before_the_cutoff(tmp_path, monkeypatch, capsys, parser):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = _store(tmp_path)
    old = _lost_completion(store, "d-old", completed_at=1001.0)
    new = _lost_completion(store, "d-new", completed_at=2001.0)
    store.close()

    assert _run(parser, "--dismiss-before", "1500", "--json") == 0
    assert json.loads(capsys.readouterr().out) == {"dismissed": [str(old)], "refused": []}
    store = _store(tmp_path)
    try:
        assert store.coordination.get_delegation(delegation_id=old).delivery_state.value == "dismissed"
        assert [row.delegation_id for row in store.coordination.list_lost_delegation_completions()] == [str(new)]
    finally:
        store.close()

    # An ISO date before every row dismisses nothing and is a clean no-op; a bad cutoff is a usage error.
    assert _run(parser, "--dismiss-before", "1970-01-01") == 0
    assert "nothing was dismissed" in capsys.readouterr().out
    assert _run(parser, "--dismiss-before", "not-a-date") == 2
    assert "--dismiss-before" in capsys.readouterr().err


def test_dismiss_flags_are_mutually_exclusive_with_reconcile(parser):
    for argv in (["--reconcile", "d1", "--dismiss", "d2"],
                 ["--reconcile", "d1", "--dismiss-before", "2026-09-30"],
                 ["--dismiss", "d1", "--dismiss-before", "2026-09-30"]):
        with pytest.raises(SystemExit) as excinfo:
            parser.parse_args(["sessions", "lost-completions", *argv])
        assert excinfo.value.code == 2
