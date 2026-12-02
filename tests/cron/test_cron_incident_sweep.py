"""Unannounced cron incident sweeper: exactly one announcement, stamped only after a delivered send.

The gap under test: a failure whose alert never left the process (job lane ``local``, a failed or
suppressed send) records an incident with ``alerted_at`` NULL, and the next green run resolves it
silently. The sweeper announces such rows once and only stamps ``alerted_at`` after delivery.
"""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cron import incident_sweep, incidents
from hermes_time import now as _hermes_now


def _point_db(monkeypatch, tmp_path):
    """Point the incident store at a throwaway executions.db (same shape the scheduler uses)."""
    monkeypatch.setattr(incidents, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")


def _backdate(incident_id: str, minutes: int) -> None:
    """Move ``first_seen_at`` into the past so the row clears the sweep age gate."""
    seen = (_hermes_now() - timedelta(minutes=minutes)).isoformat()
    with incidents._transaction() as conn:
        conn.execute(
            "UPDATE cron_incidents SET first_seen_at=?, last_seen_at=? WHERE id=?",
            (seen, seen, incident_id),
        )


def _job(job_id: str, *, deliver="slack:C1", failure_deliver=None, name="sweep probe"):
    return {"id": job_id, "name": name, "deliver": deliver, "failure_deliver": failure_deliver}


def _recorder():
    sent: list[tuple[str, str]] = []

    def deliver(lane, text, *, job=None):
        sent.append((lane, text))

    return sent, deliver


class TestAnnounceOnce:
    def test_synthetic_incident_produces_exactly_one_alert_and_sets_alerted_at(
        self, monkeypatch, tmp_path
    ):
        _point_db(monkeypatch, tmp_path)
        inc_id, _ = incidents.upsert_incident("job-1", "boom: provider 500", job_name="job one")
        _backdate(inc_id, 60)
        sent, deliver = _recorder()

        report = incident_sweep.sweep_unannounced(
            deliver=deliver, job_lookup=lambda jid: _job(jid)
        )

        assert report["alerted"] == [inc_id]
        assert report["pending"] == 1
        assert len(sent) == 1
        lane, text = sent[0]
        assert lane == "slack:C1"
        assert inc_id in text and "boom: provider 500" in text
        row = incidents.get_incident(inc_id)
        assert row["alerted_at"]
        assert row["state"] == "alerted"

        # Second pass: the stamped row is no longer pending, so nothing is sent again.
        again = incident_sweep.sweep_unannounced(
            deliver=deliver, job_lookup=lambda jid: _job(jid)
        )
        assert again["pending"] == 0 and again["alerted"] == []
        assert len(sent) == 1
        assert incidents.get_incident(inc_id)["alerted_at"] == row["alerted_at"]

    def test_fresh_incident_waits_for_the_in_run_path(self, monkeypatch, tmp_path):
        """Younger than the age gate: the failing run still owns the first attempt."""
        _point_db(monkeypatch, tmp_path)
        inc_id, _ = incidents.upsert_incident("job-1", "fresh failure")
        sent, deliver = _recorder()

        report = incident_sweep.sweep_unannounced(
            deliver=deliver, job_lookup=lambda jid: _job(jid)
        )

        assert report["pending"] == 0 and sent == []
        assert incidents.get_incident(inc_id)["alerted_at"] is None


class TestDeliveryFailure:
    def test_failed_send_leaves_null_and_retries(self, monkeypatch, tmp_path):
        _point_db(monkeypatch, tmp_path)
        inc_id, _ = incidents.upsert_incident("job-1", "discord is down")
        _backdate(inc_id, 60)

        def broken(lane, text, *, job=None):
            return "discord: connection refused"

        report = incident_sweep.sweep_unannounced(
            deliver=broken, job_lookup=lambda jid: _job(jid)
        )
        assert report["failed"] == [inc_id]
        assert report["errors"]["job-1"].startswith("discord:")
        row = incidents.get_incident(inc_id)
        assert row["alerted_at"] is None, "a failed send must never look like an announcement"
        assert row["state"] == "detected"

        sent, deliver = _recorder()
        retry = incident_sweep.sweep_unannounced(
            deliver=deliver, job_lookup=lambda jid: _job(jid)
        )
        assert retry["alerted"] == [inc_id] and len(sent) == 1
        assert incidents.get_incident(inc_id)["alerted_at"]

    def test_exception_in_delivery_does_not_escape_run(self, monkeypatch, tmp_path):
        _point_db(monkeypatch, tmp_path)
        inc_id, _ = incidents.upsert_incident("job-1", "kaboom")
        _backdate(inc_id, 60)

        def exploding(lane, text, *, job=None):
            raise RuntimeError("transport exploded")

        report = incident_sweep.run(
            force=True, deliver=exploding, job_lookup=lambda jid: _job(jid)
        )
        assert "transport exploded" in report["error"]
        assert incidents.get_incident(inc_id)["alerted_at"] is None

    def test_notice_hidden_by_every_target_is_not_an_announcement(self, monkeypatch, tmp_path):
        """The real delivery seam reports success for a suppressed send; that is not an alert."""
        from cron import scheduler_delivery

        _point_db(monkeypatch, tmp_path)
        inc_id, _ = incidents.upsert_incident("job-1", "bot-chat target mutes warnings")
        _backdate(inc_id, 60)

        def suppressed_send(job, text, **kwargs):
            job["_notification_all_targets_suppressed"] = True

        monkeypatch.setattr(scheduler_delivery, "_deliver_result", suppressed_send)

        report = incident_sweep.run(
            force=True, job_lookup=lambda jid: _job(jid, deliver="bot-chat:scout")
        )

        assert report["failed"] == [inc_id]
        assert incidents.get_incident(inc_id)["alerted_at"] is None


class TestRetryCadence:
    def test_interval_gate_skips_a_second_tick_and_is_per_profile_home(
        self, monkeypatch, tmp_path
    ):
        """One gateway ticks every profile: the retry window must not starve the other homes."""
        _point_db(monkeypatch, tmp_path)
        inc_id, _ = incidents.upsert_incident("job-1", "still unannounced")
        _backdate(inc_id, 60)
        monkeypatch.setattr(incident_sweep, "_LAST_ATTEMPT", {})
        home = {"key": "/home/a"}
        monkeypatch.setattr(incident_sweep, "_home_key", lambda: home["key"])

        sent, deliver = _recorder()
        first = incident_sweep.run(deliver=deliver, job_lookup=lambda jid: _job(jid))
        assert first["alerted"] == [inc_id]

        # Same home, next tick: gated.
        assert incident_sweep.run(deliver=deliver) == {"skipped": "interval"}
        assert len(sent) == 1

        # Another profile's home sweeps its own ledger immediately.
        inc_b, _ = incidents.upsert_incident("job-2", "other profile failure")
        _backdate(inc_b, 60)
        home["key"] = "/home/b"
        second = incident_sweep.run(deliver=deliver, job_lookup=lambda jid: _job(jid))
        assert second["alerted"] == [inc_b]
        assert len(sent) == 2


class TestConcurrentSweeps:
    def test_second_sweeper_of_the_same_home_does_not_announce(self, monkeypatch, tmp_path):
        """Two processes sweeping one ledger must not both send the same pending row."""
        _point_db(monkeypatch, tmp_path)
        monkeypatch.setattr(incident_sweep, "FORCED_LOCK_WAIT_SECONDS", 0.0)
        inc_id, _ = incidents.upsert_incident("job-1", "one row, two sweepers")
        _backdate(inc_id, 60)
        sent, deliver = _recorder()

        with incident_sweep.sweep_lock() as acquired:
            assert acquired
            report = incident_sweep.run(
                force=True, deliver=deliver, job_lookup=lambda jid: _job(jid)
            )

        assert report["skipped"] == "locked"
        assert sent == []
        assert incidents.get_incident(inc_id)["alerted_at"] is None

        # The holder is gone: the next sweep announces it exactly once.
        retry = incident_sweep.run(
            force=True, deliver=deliver, job_lookup=lambda jid: _job(jid)
        )
        assert retry["alerted"] == [inc_id] and len(sent) == 1


class TestLaneResolution:
    def test_local_job_uses_the_configured_lane(self, monkeypatch, tmp_path):
        _point_db(monkeypatch, tmp_path)
        monkeypatch.setattr(incident_sweep, "configured_lane", lambda: "discord:42")
        inc_id, _ = incidents.upsert_incident("job-local", "script exited 1")
        _backdate(inc_id, 60)
        sent, deliver = _recorder()

        report = incident_sweep.sweep_unannounced(
            deliver=deliver, job_lookup=lambda jid: _job(jid, deliver="local")
        )

        assert report["alerted"] == [inc_id]
        assert [lane for lane, _ in sent] == ["discord:42"]

    def test_no_lane_stays_pending_and_doctor_reports_it(self, monkeypatch, tmp_path):
        from hermes_cli.cron import _cron_incident_doctor_issues

        _point_db(monkeypatch, tmp_path)
        monkeypatch.setattr(incident_sweep, "configured_lane", lambda: "")
        inc_id, _ = incidents.upsert_incident("job-local", "script exited 1")
        _backdate(inc_id, 60)
        sent, deliver = _recorder()

        report = incident_sweep.sweep_unannounced(
            deliver=deliver, job_lookup=lambda jid: _job(jid, deliver="local")
        )

        assert sent == []
        assert report["undeliverable"] == [inc_id]
        assert report["undeliverable_reason"].startswith("no alert lane resolved")
        assert incidents.get_incident(inc_id)["alerted_at"] is None

        issues = _cron_incident_doctor_issues()
        assert len(issues) == 1
        assert inc_id in issues[0] and "never announced" in issues[0]
        assert "no alert lane resolved" in issues[0]

    def test_origin_lane_is_not_treated_as_a_target(self):
        """`origin` needs the failing run's captured source; a sweep has none."""
        assert incident_sweep.resolve_lane({"deliver": "origin"}) == ""
        assert incident_sweep.resolve_lane({"deliver": "local"}) == ""

    def test_doctor_does_not_mint_a_ledger(self, monkeypatch, tmp_path):
        """A profile that never ran cron has no executions.db; checking it must not create one."""
        from hermes_cli.cron import _cron_incident_doctor_issues

        _point_db(monkeypatch, tmp_path)
        ledger = tmp_path / "cron" / "executions.db"
        assert not ledger.exists()

        assert _cron_incident_doctor_issues() == []
        assert not ledger.exists()


class TestSchedulerStampsOnlyOnConfirmedDelivery:
    """The producer side: ``alerted_at`` may only move when a send actually left the process.

    ``_deliver_crash_failure`` classifies the outcome (``delivered`` / ``not_configured`` /
    ``suppressed`` …). A notice that resolved no target (``not_configured``) or was suppressed
    reached nobody, so the incident must stay unannounced for the sweeper — otherwise the row
    looks announced and the operator is never told.
    """

    @staticmethod
    def _job(**overrides):
        job = {"id": "job-crash", "name": "crash probe", "deliver": "slack:C1"}
        job.update(overrides)
        return job

    def _run(self, monkeypatch, job):
        from cron import scheduler as sched

        monkeypatch.setattr(sched, "_deliver_result", lambda *a, **kw: None)
        return sched._deliver_crash_failure(job, "provider 500", adapters=None, loop=None)

    def test_unresolved_origin_does_not_stamp(self, monkeypatch, tmp_path):
        _point_db(monkeypatch, tmp_path)
        job = self._job(deliver="origin")

        _error, outcome = self._run(monkeypatch, job)

        assert outcome == "not_configured", outcome
        rows = incidents.list_incidents()
        assert len(rows) == 1 and rows[0]["alerted_at"] is None, (
            "a notice that resolved no target never reached the operator"
        )

    def test_delivered_stamps_the_incident(self, monkeypatch, tmp_path):
        _point_db(monkeypatch, tmp_path)

        _error, outcome = self._run(monkeypatch, self._job())

        assert outcome == "delivered", outcome
        rows = incidents.list_incidents()
        assert len(rows) == 1
        assert rows[0]["alerted_at"], "a delivered failure ping marks the incident alerted"
        assert rows[0]["state"] == "alerted"


class TestNoLedgerSideEffects:
    def test_sweep_does_not_create_a_ledger_for_a_profile_that_never_ran_cron(
        self, monkeypatch, tmp_path
    ):
        """The housekeeping tick serves every profile; a profile with no cron history must not
        grow a `cron/executions.db` just because it was swept."""
        db = tmp_path / "cron" / "executions.db"
        monkeypatch.setattr(incidents, "EXECUTIONS_FILE", db)
        assert not db.exists()
        sent, deliver = _recorder()

        report = incident_sweep.sweep_unannounced(deliver=deliver)

        assert report["pending"] == 0 and sent == []
        assert not db.exists(), "the sweep must not mint a ledger for an untouched profile"


class TestTerminalRows:
    def test_resolved_incident_is_announced_and_stays_resolved(self, monkeypatch, tmp_path):
        """The gap itself: a job recovered before anyone heard about the failure."""
        _point_db(monkeypatch, tmp_path)
        inc_id, _ = incidents.upsert_incident("job-1", "nightly timeout")
        _backdate(inc_id, 120)
        incidents.close_incidents_for_recovered_job("job-1")
        assert incidents.get_incident(inc_id)["state"] == "resolved"
        assert incidents.get_incident(inc_id)["alerted_at"] is None
        sent, deliver = _recorder()

        report = incident_sweep.sweep_unannounced(
            deliver=deliver, job_lookup=lambda jid: _job(jid)
        )

        assert report["alerted"] == [inc_id] and len(sent) == 1
        row = incidents.get_incident(inc_id)
        assert row["alerted_at"], "the announcement is recorded even on a resolved row"
        assert row["state"] == "resolved", "announcing must not re-open a resolved incident"

    def test_ack_of_never_alerted_row_records_the_silence(self, monkeypatch, tmp_path):
        _point_db(monkeypatch, tmp_path)
        inc_id, _ = incidents.upsert_incident("job-1", "operator looked at it")
        assert incidents.ack_incident(inc_id)

        row = incidents.get_incident(inc_id)
        assert row["state"] == "closed" and row["alerted_at"] is None
        assert row["silenced_at"] and row["silence_reason"] == incidents.SILENCE_REASON_OPERATOR_ACK

        sent, deliver = _recorder()
        report = incident_sweep.sweep_unannounced(
            deliver=deliver, job_lookup=lambda jid: _job(jid)
        )
        assert sent == [] and report["pending"] == 0

    def test_pre_silencing_closed_rows_are_normalized_once(self, monkeypatch, tmp_path):
        """Rows acked before the silence columns existed must not page the operator again."""
        _point_db(monkeypatch, tmp_path)
        inc_id, _ = incidents.upsert_incident("job-1", "legacy acked failure")
        _backdate(inc_id, 60)
        with incidents._transaction() as conn:  # simulate the pre-migration row
            conn.execute(
                "UPDATE cron_incidents SET state='closed', acked_at=?, silenced_at=NULL, "
                "silence_reason=NULL WHERE id=?",
                (_hermes_now().isoformat(), inc_id),
            )
        sent, deliver = _recorder()

        report = incident_sweep.sweep_unannounced(
            deliver=deliver, job_lookup=lambda jid: _job(jid)
        )

        assert report["normalized_acked"] == 1
        assert sent == [] and report["alerted"] == []
        row = incidents.get_incident(inc_id)
        assert row["silenced_at"] and row["silence_reason"]
        assert row["alerted_at"] is None

        # Idempotent: a second pass finds nothing to normalize or announce.
        again = incident_sweep.sweep_unannounced(
            deliver=deliver, job_lookup=lambda jid: _job(jid)
        )
        assert "normalized_acked" not in again and again["pending"] == 0

    def test_explicit_silence_survives_a_reopen(self, monkeypatch, tmp_path):
        """A silenced row that re-opens (job broke again) must alert again, not stay silent."""
        _point_db(monkeypatch, tmp_path)
        inc_id, _ = incidents.upsert_incident("job-1", "same signature")
        assert incidents.silence_incident(inc_id, "stale backlog")
        incidents.close_incidents_for_recovered_job("job-1")
        incidents.upsert_incident("job-1", "same signature")  # resolved -> detected reopen

        row = incidents.get_incident(inc_id)
        assert row["state"] == "detected"
        assert row["alerted_at"] is None
        assert row["silenced_at"] is None and row["silence_reason"] is None

        _backdate(inc_id, 60)
        sent, deliver = _recorder()
        report = incident_sweep.sweep_unannounced(
            deliver=deliver, job_lookup=lambda jid: _job(jid)
        )
        assert report["alerted"] == [inc_id] and len(sent) == 1
