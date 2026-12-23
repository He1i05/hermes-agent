"""``hermes sessions lost-completions``: detect async delegation completions whose delivery was
dropped without reaching their parent, and reconcile one back to pending — the next delivery claim
remains the single-consumer fence, and a delivered row is never listed or reopened."""
import argparse
import json

import pytest

from persistence import DelegationId, SessionId
from persistence.authority.coordination import OwnerStamp


def _store(tmp_path):
    from persistence_assembly import open_persistence, profile_scope
    return open_persistence(profile_scope(home=tmp_path), eager=True)


def _dispatch(store, delegation_id):
    coord = store.coordination
    did = DelegationId(delegation_id)
    coord.record_delegation_dispatch(delegation_id=did, origin_session="route-1", origin_ui_session_id="ui-1",
                                     parent_session_id=SessionId("parent-1"), dispatched_at=1000.0,
                                     owner=OwnerStamp(pid=1, started_at=1), task={"goal": "g"}, origin_session_id="origin-1")
    coord.record_delegation_completion(delegation_id=did, state="completed", completed_at=1001.0,
                                       event={"delegation_id": str(did), "status": "completed"},
                                       result={"status": "completed"})
    return did


def _lost_completion(store, delegation_id="d-lost"):
    coord = store.coordination
    did = _dispatch(store, delegation_id)
    assert coord.claim_delivery(delegation_id=did, claim_id="c1")
    assert coord.drop_delivery(delegation_id=did, claim_id="c1")
    return did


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
