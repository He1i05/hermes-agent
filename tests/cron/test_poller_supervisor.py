"""Poller supervisor: one timer, N predicates, no double delivery, no dropped predicate.

Regression for kanban t_ebe7a430 § "cron queue is 92% pollers": four pollers (712 executions/day,
975 of 997 rows suppressed) become predicates of one supervisor. Each test pins one of the
invariants the supervisor must hold for that consolidation to be safe — the schedule each
predicate carried, isolation between predicates, and at-most-once delivery.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from cron import poller_supervisor as ps


class Clock:
    """Mutable wall clock so interval arithmetic is asserted, never slept through."""

    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _spec(name: str, interval: float, **kwargs) -> ps.PollerSpec:
    return ps.PollerSpec(
        name=name,
        script=Path(f"/nonexistent/{name}.py"),
        interval_seconds=interval,
        **kwargs,
    )


class Recorder:
    """Runner double: records every predicate the supervisor actually evaluated."""

    def __init__(self, outputs: dict[str, str] | None = None) -> None:
        self.outputs = outputs or {}
        self.calls: list[str] = []
        self.failures: dict[str, str] = {}

    def __call__(self, spec: ps.PollerSpec) -> tuple[str, str | None]:
        self.calls.append(spec.name)
        if spec.name in self.failures:
            return "", self.failures[spec.name]
        return self.outputs.get(spec.name, ""), None


def _supervisor(tmp_path, specs, *, clock=None, runner=None, deliver=None):
    return ps.PollerSupervisor(
        specs,
        state_path=tmp_path / "poller_supervisor_state.json",
        runner=runner or Recorder(),
        deliver=deliver,
        clock=clock or Clock(),
    )


# ---------------------------------------------------------------------------
# One timer, every predicate, each on its own interval
# ---------------------------------------------------------------------------


def test_one_tick_invokes_every_configured_predicate_once(tmp_path):
    """The consolidation itself: four predicates, one tick, four evaluations, no spawns."""
    clock = Clock()
    runner = Recorder()
    specs = [
        _spec("gate-notifier", 300),
        _spec("release-watchdog", 300),
        _spec("scheduled-wake", 900),
        _spec("push-claim", 900),
    ]
    supervisor = _supervisor(tmp_path, specs, clock=clock, runner=runner)

    runs = supervisor.tick()

    assert sorted(runner.calls) == sorted(s.name for s in specs)
    assert {run.outcome for run in runs} == {ps.PollerOutcome.QUIET}


def test_one_tick_runs_four_real_script_predicates_from_config(tmp_path):
    """End-to-end acceptance: four scripts on disk, one config block, ONE tick, four runs.

    This is the shape the card replaces: four separate `no_agent` spawns become four in-process
    calls from a single supervisor tick, and each script still sees ``python script.py``
    semantics (its own argv, stdout as payload, return value as exit code).
    """
    home = tmp_path / "home"
    scripts = home / "scripts"
    scripts.mkdir(parents=True)
    names = ["gate-notifier", "release-watchdog", "scheduled-wake", "push-claim"]
    for name in names:
        (scripts / f"{name}.py").write_text(
            "import pathlib, sys\n"
            "def main():\n"
            "    marker = pathlib.Path(__file__).with_suffix('.runs')\n"
            "    marker.write_text(str(int(marker.read_text() or 0) + 1) if marker.exists() else '1')\n"
            "    assert sys.argv == [__file__], sys.argv\n",
            encoding="utf-8",
        )
    block = {
        "enabled": True,
        "predicates": [
            {"name": name, "script": f"{name}.py", "interval_seconds": 300 if i < 2 else 900}
            for i, name in enumerate(names)
        ],
    }

    specs = ps.specs_from_config(block, home=home)
    supervisor = ps.PollerSupervisor(
        specs, state_path=home / "cron" / ps.STATE_FILENAME, runner=ps.run_script_predicate
    )
    runs = supervisor.tick()

    assert sorted(run.name for run in runs) == sorted(names)
    assert {run.outcome for run in runs} == {ps.PollerOutcome.QUIET}
    for name in names:
        assert (scripts / f"{name}.runs").read_text() == "1", name


def test_each_predicate_keeps_its_own_interval(tmp_path):
    """A predicate is re-evaluated on ITS cron period, not on the supervisor's tick rate."""
    clock = Clock()
    runner = Recorder()
    specs = [_spec("every-5m", 300), _spec("every-15m", 900)]
    supervisor = _supervisor(tmp_path, specs, clock=clock, runner=runner)

    supervisor.tick()
    assert runner.calls == ["every-5m", "every-15m"]

    clock.advance(60)
    supervisor.tick()
    assert runner.calls == ["every-5m", "every-15m"], "an early tick must evaluate nothing"

    clock.advance(240)  # t=300
    supervisor.tick()
    assert runner.calls == ["every-5m", "every-15m", "every-5m"]

    clock.advance(600)  # t=900
    supervisor.tick()
    assert runner.calls[-2:] == ["every-5m", "every-15m"], "both are due at their own period"


def test_a_long_gap_runs_each_predicate_once_not_a_burst(tmp_path):
    clock = Clock()
    runner = Recorder()
    supervisor = _supervisor(tmp_path, [_spec("p", 300)], clock=clock, runner=runner)
    supervisor.tick()
    runner.calls.clear()

    clock.advance(6 * 3600)  # gateway was down for six hours
    supervisor.tick()
    clock.advance(1)
    supervisor.tick()

    assert runner.calls == ["p"], "catch-up is one evaluation, never one per missed slot"


def test_backwards_clock_makes_a_predicate_due_rather_than_stalled(tmp_path):
    clock = Clock()
    runner = Recorder()
    supervisor = _supervisor(tmp_path, [_spec("p", 300)], clock=clock, runner=runner)
    supervisor.tick()
    runner.calls.clear()

    clock.advance(-10_000)  # NTP step backwards
    supervisor.tick()

    assert runner.calls == ["p"]


# ---------------------------------------------------------------------------
# No silently dropped predicate
# ---------------------------------------------------------------------------


def test_a_failing_predicate_is_recorded_and_its_siblings_still_run(tmp_path):
    clock = Clock()
    runner = Recorder()
    runner.failures["broken"] = "RuntimeError: board is gone"
    specs = [_spec("broken", 300), _spec("healthy", 300)]
    supervisor = _supervisor(tmp_path, specs, clock=clock, runner=runner)

    runs = supervisor.tick()

    outcomes = {run.name: run.outcome for run in runs}
    assert outcomes == {"broken": ps.PollerOutcome.FAILED, "healthy": ps.PollerOutcome.QUIET}
    assert "board is gone" in {run.name: run.error for run in runs}["broken"]

    state = json.loads((tmp_path / "poller_supervisor_state.json").read_text(encoding="utf-8"))
    assert state["predicates"]["broken"]["last_error"].startswith("RuntimeError")
    assert state["predicates"]["broken"]["consecutive_failures"] == 1
    assert state["predicates"]["healthy"]["last_error"] is None

    clock.advance(300)
    supervisor.tick()
    assert runner.calls.count("broken") == 2, "a failed predicate stays due; it is never dropped"


def test_an_unimportable_script_is_a_loud_failure_not_a_silent_skip(tmp_path):
    spec = _spec("missing", 300)  # script path does not exist
    supervisor = _supervisor(tmp_path, [spec], runner=ps.run_script_predicate)

    runs = supervisor.tick()

    assert runs[0].outcome is ps.PollerOutcome.FAILED
    assert "script not found" in runs[0].error


def test_a_timing_out_predicate_does_not_starve_its_siblings(tmp_path):
    """Isolation boundary: the hung poll reports, the other three still evaluate."""
    clock = Clock()
    release = threading.Event()
    started = threading.Event()

    def runner(spec: ps.PollerSpec) -> tuple[str, str | None]:
        if spec.name == "hung":
            started.set()
            release.wait(30)
            return "", None
        return "", None

    specs = [_spec("hung", 300, timeout_seconds=0.05), _spec("a", 300), _spec("b", 300), _spec("c", 300)]
    supervisor = _supervisor(tmp_path, specs, clock=clock, runner=runner)
    try:
        runs = supervisor.tick()
        outcomes = {run.name: run.outcome for run in runs}
        assert started.is_set()
        assert outcomes["hung"] is ps.PollerOutcome.TIMEOUT
        assert outcomes["a"] is outcomes["b"] is outcomes["c"] is ps.PollerOutcome.QUIET

        clock.advance(300)
        again = {run.name: run.outcome for run in supervisor.tick()}
        assert again["hung"] is ps.PollerOutcome.SKIPPED, "single-flight: no second concurrent copy"
    finally:
        release.set()


# ---------------------------------------------------------------------------
# No double delivery
# ---------------------------------------------------------------------------


def test_a_payload_is_delivered_exactly_once(tmp_path):
    """One evaluation → one delivery. A state-tracked poller goes quiet afterwards."""
    clock = Clock()
    payloads = ["KANBAN-WATCHDOG stuck: t_1\n"]
    runner = Recorder()
    original = runner.__call__

    def once(spec):
        if payloads:
            runner.calls.append(spec.name)
            return payloads.pop(), None
        return original(spec)

    delivered: list[str] = []
    supervisor = _supervisor(
        tmp_path, [_spec("p", 300, deliver="discord:1")], clock=clock, runner=once,
        deliver=lambda spec, payload: delivered.append(payload),
    )

    supervisor.tick()
    clock.advance(300)
    supervisor.tick()

    assert runner.calls == ["p", "p"], "the predicate ran twice (its own interval)"
    assert delivered == ["KANBAN-WATCHDOG stuck: t_1\n"], "but the alert was sent once"


def test_an_undelivered_payload_is_retried_without_re_evaluating_the_predicate(tmp_path):
    clock = Clock()
    runner = Recorder({"p": "alert"})
    attempts = {"n": 0}

    def deliver(spec, payload):
        attempts["n"] += 1
        return "adapter offline" if attempts["n"] == 1 else None

    supervisor = _supervisor(
        tmp_path, [_spec("p", 3600, deliver="discord:1")], clock=clock, runner=runner, deliver=deliver
    )

    first = supervisor.tick()
    assert first[0].outcome is ps.PollerOutcome.UNDELIVERED
    state = json.loads((tmp_path / "poller_supervisor_state.json").read_text(encoding="utf-8"))
    assert state["predicates"]["p"]["pending"]["payload"] == "alert"

    clock.advance(5)  # still inside the 30 s retry backoff: nothing is attempted
    assert supervisor.tick() == []

    clock.advance(26)  # t=31: the payload, not the predicate, is retried
    second = supervisor.tick()

    assert runner.calls == ["p"], "the predicate must not run again just because delivery failed"
    assert second[0].outcome is ps.PollerOutcome.DELIVERED
    assert attempts["n"] == 2
    state = json.loads((tmp_path / "poller_supervisor_state.json").read_text(encoding="utf-8"))
    assert state["predicates"]["p"]["pending"] is None


def test_an_undelivered_payload_backs_off_instead_of_hot_looping(tmp_path):
    """A target that is down for an hour must not be pressed on every 5 s loop cycle."""
    clock = Clock()
    runner = Recorder({"p": "alert"})
    attempts: list[float] = []

    def deliver(spec, payload):
        attempts.append(clock.now)
        return "adapter offline"

    supervisor = _supervisor(
        tmp_path, [_spec("p", 3600, deliver="discord:1")], clock=clock, runner=runner, deliver=deliver
    )

    supervisor.tick()          # evaluation + first failed delivery at t=0
    assert len(attempts) == 1

    for elapsed in (5, 20):    # t=5, t=25: still inside the 30 s base delay
        clock.advance(elapsed)
        supervisor.tick()
    assert len(attempts) == 1

    clock.advance(6)           # t=31: first retry
    supervisor.tick()
    assert len(attempts) == 2

    clock.advance(29)          # t=60: the next retry waits 60 s now
    supervisor.tick()
    assert len(attempts) == 2

    clock.advance(2)           # t=62: second retry
    supervisor.tick()
    assert len(attempts) == 3

    state = json.loads((tmp_path / "poller_supervisor_state.json").read_text(encoding="utf-8"))
    assert state["predicates"]["p"]["pending"]["retry_attempts"] == 2


def test_a_self_delivering_predicate_is_not_delivered_again(tmp_path):
    """The gate notifier POSTs its own digest; its stdout must never be re-sent."""
    clock = Clock()
    runner = Recorder({"gate": "already posted\n"})
    delivered: list[str] = []
    supervisor = _supervisor(
        tmp_path,
        [_spec("gate", 300, deliver="discord:1", self_delivering=True)],
        clock=clock,
        runner=runner,
        deliver=lambda spec, payload: delivered.append(payload),
    )

    runs = supervisor.tick()

    assert delivered == []
    assert runs[0].outcome is ps.PollerOutcome.DELIVERED


def test_local_output_is_never_delivered(tmp_path):
    clock = Clock()
    runner = Recorder({"wake": "t_1: due -> woken\n"})
    delivered: list[str] = []
    supervisor = _supervisor(
        tmp_path, [_spec("wake", 900, deliver="local")], clock=clock, runner=runner,
        deliver=lambda spec, payload: delivered.append(payload),
    )

    runs = supervisor.tick()

    assert delivered == []
    assert runs[0].outcome is ps.PollerOutcome.QUIET
    assert runs[0].payload_chars == len("t_1: due -> woken")


# ---------------------------------------------------------------------------
# Schedule survives a restart
# ---------------------------------------------------------------------------


def test_state_survives_a_restart_so_a_restart_is_not_a_burst(tmp_path):
    clock = Clock()
    runner = Recorder()
    specs = [_spec("p", 300)]
    first = _supervisor(tmp_path, specs, clock=clock, runner=runner)
    first.tick()
    runner.calls.clear()

    clock.advance(60)
    second = _supervisor(tmp_path, specs, clock=clock, runner=runner)  # simulated restart

    assert second.due_specs() == []
    second.tick()
    assert runner.calls == []
    assert second.status()["predicates"]["p"]["runs"] == 1


def test_status_reports_how_overdue_a_predicate_is(tmp_path):
    clock = Clock()
    supervisor = _supervisor(tmp_path, [_spec("p", 300)], clock=clock)
    supervisor.tick()

    clock.advance(1000)
    status = supervisor.status()

    assert status["predicates"]["p"]["overdue_seconds"] == pytest.approx(700)


# ---------------------------------------------------------------------------
# Config: off by default, fail closed when enabled and unusable
# ---------------------------------------------------------------------------


def test_supervisor_config_is_none_without_the_block():
    assert ps.supervisor_config({"cron": {}}) is None
    assert ps.supervisor_config(None) is None
    assert ps.supervisor_enabled(None) is False


def test_enabled_without_predicates_refuses_to_run(tmp_path):
    with pytest.raises(ps.PollerConfigError, match="predicates declared"):
        ps.specs_from_config({"enabled": True, "predicates": []}, home=tmp_path)


@pytest.mark.parametrize(
    "row, match",
    [
        ({"name": "x"}, "script is required"),
        ({"name": "x", "script": "x.py"}, "interval_seconds"),
        ({"name": "x", "script": "x.py", "interval_seconds": 0}, "interval_seconds"),
        ({"name": "x", "script": "x.py", "interval_seconds": 5, "timeout_seconds": -1}, "timeout_seconds"),
    ],
)
def test_invalid_predicate_rows_fail_closed(tmp_path, row, match):
    with pytest.raises(ps.PollerConfigError, match=match):
        ps.specs_from_config({"enabled": True, "predicates": [row]}, home=tmp_path)


def test_duplicate_predicate_names_are_refused(tmp_path):
    row = {"name": "x", "script": "x.py", "interval_seconds": 300}
    with pytest.raises(ps.PollerConfigError, match="duplicate name"):
        ps.specs_from_config({"enabled": True, "predicates": [row, dict(row)]}, home=tmp_path)


def test_the_boot_contract_builds_a_thread_without_starting_it(tmp_path, monkeypatch):
    """Gateway boot hands the thread to ``process_ownership.start_writer``, which starts it.

    Starting it in ``build_thread`` too raises ``threads can only be started once`` inside the
    boot path — i.e. enabling the flag would take the whole gateway down.
    """
    import contextlib
    import threading

    from gateway.runtime_ownership import process_ownership

    home = tmp_path / "home"
    (home / "scripts").mkdir(parents=True)
    (home / "scripts" / "x.py").write_text("def main():\n    pass\n", encoding="utf-8")
    monkeypatch.setattr(
        ps,
        "_load_config",
        lambda: {"cron": {"poller_supervisor": {"enabled": True, "poll_seconds": 0.25, "predicates": [
            {"name": "x", "script": "x.py", "interval_seconds": 300}
        ]}}},
    )
    monkeypatch.setattr(
        ps,
        "_profile_helpers",
        lambda: (
            lambda source: list(source() if callable(source) else source),
            contextlib.nullcontext,
            lambda entry: entry if isinstance(entry, tuple) else (None, entry),
        ),
    )
    stop = threading.Event()
    thread = None
    try:
        thread = ps.build_thread(stop, profile_homes=lambda: [(None, home)])

        assert thread is not None
        assert thread.ident is None and not thread.is_alive(), "built, not started"

        process_ownership.start_writer(thread)  # must not raise
        assert thread.is_alive()
    finally:
        stop.set()
        if thread is not None:
            thread.join(5)
        assert not thread.is_alive(), "the supervisor honours its stop event"


def test_build_thread_survives_a_config_outage(tmp_path, monkeypatch):
    """Boot must not abort because the config plane is down: no thread, one warning, gateway lives."""
    import contextlib
    import threading

    from hermes_cli.config_backend import ConfigBackendUnavailable

    def outage():
        raise ConfigBackendUnavailable("config plane down")

    monkeypatch.setattr(ps, "_load_config", outage)
    monkeypatch.setattr(
        ps,
        "_profile_helpers",
        lambda: (
            lambda source: list(source() if callable(source) else source),
            contextlib.nullcontext,
            lambda entry: entry if isinstance(entry, tuple) else (None, entry),
        ),
    )

    assert ps.build_thread(threading.Event(), profile_homes=lambda: [(None, tmp_path)]) is None


def test_specs_resolve_scripts_under_the_supervised_home(tmp_path):
    specs = ps.specs_from_config(
        {
            "enabled": True,
            "predicates": [
                {
                    "name": "gate",
                    "script": "gate.py",
                    "interval_seconds": 300,
                    "deliver": "discord:1",
                    "self_delivering": True,
                    "legacy_job_id": "449e460297d3",
                }
            ],
        },
        home=tmp_path,
    )

    assert specs[0].script == tmp_path / "scripts" / "gate.py"
    assert specs[0].self_delivering is True
    assert specs[0].job_shape() == {
        "id": "449e460297d3",
        "name": "gate",
        "deliver": "discord:1",
    }


def test_home_supervisors_stay_off_when_the_flag_is_false(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ps,
        "_load_config",
        lambda: {"cron": {"poller_supervisor": {"enabled": False, "predicates": [
            {"name": "x", "script": "x.py", "interval_seconds": 300}
        ]}}},
    )
    holder = ps.HomeSupervisors()

    assert holder.get(tmp_path) is None


def test_home_supervisors_build_one_supervisor_for_an_enabled_home(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ps,
        "_load_config",
        lambda: {"cron": {"poller_supervisor": {"enabled": True, "predicates": [
            {"name": "x", "script": "x.py", "interval_seconds": 300}
        ]}}},
    )
    holder = ps.HomeSupervisors()

    supervisor = holder.get(tmp_path)

    assert supervisor is not None
    assert supervisor.status()["state_path"] == str(
        tmp_path / "cron" / "poller_supervisor_state.json"
    )


def test_a_config_backend_outage_leaves_the_home_unserved_not_uncaught(tmp_path, monkeypatch):
    """``ConfigBackendUnavailable`` is a ``SystemExit`` on purpose (config readers must not fall
    back to defaults), so a plain ``except Exception`` would let it kill the supervisor thread or
    abort gateway boot. The home is left unserved and retried on the next cycle."""
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def outage():
        raise ConfigBackendUnavailable("config plane down")

    monkeypatch.setattr(ps, "_load_config", outage)
    holder = ps.HomeSupervisors()

    assert holder.get(tmp_path) is None  # returned, not raised


# ---------------------------------------------------------------------------
# The script contract: stdout is the payload, exit codes are verdicts
# ---------------------------------------------------------------------------


def _write_script(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "predicate.py"
    script.write_text(body, encoding="utf-8")
    return script


def test_script_predicate_payload_is_its_stdout(tmp_path):
    script = _write_script(tmp_path, "def main():\n    print('ALERT t_1 stuck')\n")
    spec = ps.PollerSpec(name="p", script=script, interval_seconds=300)

    payload, error = ps.run_script_predicate(spec)

    assert error is None
    assert payload.strip() == "ALERT t_1 stuck"


def test_script_predicate_exit_zero_is_quiet_and_non_zero_is_a_failure(tmp_path):
    quiet = _write_script(tmp_path, "import sys\ndef main():\n    sys.exit(0)\n")
    broken = tmp_path / "broken.py"
    broken.write_text("import sys\ndef main():\n    print('partial')\n    sys.exit(3)\n", encoding="utf-8")

    payload, error = ps.run_script_predicate(
        ps.PollerSpec(name="q", script=quiet, interval_seconds=300)
    )
    assert (payload, error) == ("", None)

    payload, error = ps.run_script_predicate(
        ps.PollerSpec(name="b", script=broken, interval_seconds=300)
    )
    assert payload.strip() == "partial"
    assert error == "SystemExit(3)"


def test_script_predicate_raising_is_reported_with_its_traceback(tmp_path):
    script = _write_script(tmp_path, "def main():\n    raise RuntimeError('board unreadable')\n")
    spec = ps.PollerSpec(name="p", script=script, interval_seconds=300)

    _payload, error = ps.run_script_predicate(spec)

    assert "RuntimeError: board unreadable" in error
    assert "Traceback" in error


def test_script_predicate_without_the_entry_point_is_a_config_error(tmp_path):
    script = _write_script(tmp_path, "x = 1\n")
    spec = ps.PollerSpec(name="p", script=script, interval_seconds=300, entry="evaluate")

    with pytest.raises(ps.PollerConfigError, match="no callable evaluate"):
        ps.run_script_predicate(spec)


def test_an_entry_that_takes_argv_receives_the_specs_words(tmp_path):
    """``def main(argv)`` is how a script with options exposes itself (kanban-scheduled-wake.py);
    a no-arg call would surface as a TypeError that looks like a broken predicate."""
    script = _write_script(
        tmp_path,
        "def main(argv):\n"
        "    print('argv=' + ','.join(argv))\n",
    )

    payload, error = ps.run_script_predicate(
        ps.PollerSpec(name="p", script=script, interval_seconds=300, argv=("--dry-run",))
    )
    assert (payload.strip(), error) == ("argv=--dry-run", None)

    payload, error = ps.run_script_predicate(
        ps.PollerSpec(name="q", script=script, interval_seconds=300)
    )
    assert (payload.strip(), error) == ("argv=", None), "an empty argv list, not a TypeError"


def test_a_script_that_parses_sys_argv_sees_only_its_own_command_line(tmp_path):
    """The cron contract is ``python script.py`` — an in-process call must not leak the
    supervisor's argv into a poller's argparse (both kanban watchdogs parse their own argv)."""
    script = _write_script(
        tmp_path,
        "import sys\n"
        "def main():\n"
        "    print('args=' + ','.join(sys.argv[1:]))\n",
    )

    payload, error = ps.run_script_predicate(
        ps.PollerSpec(name="p", script=script, interval_seconds=300)
    )
    assert (payload.strip(), error) == ("args=", None)

    payload, error = ps.run_script_predicate(
        ps.PollerSpec(name="q", script=script, interval_seconds=300, argv=("--db", "/tmp/x"))
    )
    assert (payload.strip(), error) == ("args=--db,/tmp/x", None)


def test_a_script_runs_once_per_process_not_once_per_poll(tmp_path):
    """The CPU saving: module import cost is paid once, evaluations are then in-process."""
    script = _write_script(
        tmp_path,
        "import pathlib\n"
        "counter = pathlib.Path(__file__).with_suffix('.runs')\n"
        "counter.write_text(str(int(counter.read_text() or 0) + 1) if counter.exists() else '1')\n"
        "def main():\n    print('x')\n",
    )
    clock = Clock()
    spec = ps.PollerSpec(name="p", script=script, interval_seconds=300)
    supervisor = _supervisor(tmp_path, [spec], clock=clock)
    supervisor._runner = ps.run_script_predicate  # the real loader, not the recorder

    supervisor.tick()
    clock.advance(300)
    supervisor.tick()
    clock.advance(300)
    supervisor.tick()

    assert (tmp_path / "predicate.runs").read_text() == "1"


def test_a_non_zero_return_value_is_a_failure_not_a_quiet_success(tmp_path):
    """``def main(argv=None) -> int`` is how the kanban watchdogs are written, and under
    ``python script.py`` that value IS the exit code: cron calls a non-zero exit a failed run.
    Discarding the return would report a poller that could not take its lock as a delivered
    alert (push-claim-watchdog returns 1 on exactly that path)."""
    script = _write_script(
        tmp_path,
        "import sys\n"
        "def main(argv=None):\n"
        "    print('PUSH-CLAIM-WATCHDOG LOCK-ERROR cannot create /run/lock/x')\n"
        "    return 1\n",
    )

    payload, error = ps.run_script_predicate(
        ps.PollerSpec(name="p", script=script, interval_seconds=300)
    )

    assert error == "exit status 1"
    assert "LOCK-ERROR" in payload, "the diagnostic still travels as the payload"


def test_stderr_is_captured_into_the_error_not_printed_past_the_supervisor(tmp_path):
    """A poller that reports its fatality on stderr (kanban-scheduled-wake does) must have that
    text in its recorded failure, exactly as the cron job's log would have carried it."""
    script = _write_script(
        tmp_path,
        "import sys\n"
        "def main(argv):\n"
        "    print('scheduled-wake: no board at /x', file=sys.stderr)\n"
        "    return 1\n",
    )

    payload, error = ps.run_script_predicate(
        ps.PollerSpec(name="p", script=script, interval_seconds=300)
    )

    assert payload == ""
    assert error == "exit status 1\nscheduled-wake: no board at /x"


def test_another_threads_print_is_not_captured_as_the_payload(tmp_path):
    """``sys.stdout`` is a process global: a poll running beside the gateway must not adopt
    another thread's output, which would turn a quiet poll into a delivered message."""
    script = _write_script(
        tmp_path,
        "import threading\n"
        "def _noise():\n"
        "    print('gateway chatter')\n"
        "def main():\n"
        "    thread = threading.Thread(target=_noise)\n"
        "    thread.start()\n"
        "    thread.join()\n",
    )

    payload, error = ps.run_script_predicate(
        ps.PollerSpec(name="p", script=script, interval_seconds=300)
    )

    assert (payload, error) == ("", None)


def test_the_attempt_is_persisted_before_the_predicate_runs(tmp_path):
    """Crash safety: a predicate that dies mid-run must already be marked attempted, or the next
    tick treats it as never run and re-delivers what the script already sent."""
    seen: dict = {}

    def runner(spec: ps.PollerSpec):
        state = json.loads((tmp_path / "poller_supervisor_state.json").read_text(encoding="utf-8"))
        seen.update(state["predicates"][spec.name])
        return "", None

    supervisor = _supervisor(tmp_path, [_spec("p", 300)], runner=runner)

    supervisor.tick()

    assert seen["last_attempt"] is not None
    assert seen["runs"] == 1


def test_a_dry_run_never_parks_a_payload_for_a_later_tick(tmp_path):
    """``--no-deliver`` records the attempt and drops the text. Parking it as pending would send
    an alert from a deliberately silent run the moment a delivering tick came along."""
    clock = Clock()
    runner = Recorder({"p": "ALERT t_1 stuck"})
    dry = _supervisor(tmp_path, [_spec("p", 300, deliver="discord:1")], clock=clock, runner=runner)

    first = dry.tick()
    assert first[0].outcome is ps.PollerOutcome.UNDELIVERED
    state = json.loads((tmp_path / "poller_supervisor_state.json").read_text(encoding="utf-8"))
    assert state["predicates"]["p"]["pending"] is None

    delivered: list[str] = []
    clock.advance(5)
    live = _supervisor(
        tmp_path, [_spec("p", 300, deliver="discord:1")], clock=clock, runner=runner,
        deliver=lambda spec, payload: delivered.append(payload),
    )
    live.tick()

    assert delivered == []


def test_a_single_flighted_predicate_does_not_re_report_every_cycle(tmp_path):
    """A hung poll holds its slot, but the skip must advance the attempt clock — otherwise the
    predicate stays due and the loop re-reports the same skip four times a second."""
    clock = Clock()
    release = threading.Event()

    def runner(spec: ps.PollerSpec):
        if spec.name == "hung":
            release.wait(30)
        return "", None

    supervisor = _supervisor(
        tmp_path, [_spec("hung", 300, timeout_seconds=0.05)], clock=clock, runner=runner
    )
    try:
        supervisor.tick()
        clock.advance(300)
        assert supervisor.tick()[0].outcome is ps.PollerOutcome.SKIPPED
        assert supervisor.next_due_in() > 100, "a skipped predicate is not immediately due again"
    finally:
        release.set()


# ---------------------------------------------------------------------------
# Delivery parity with the no_agent job path
# ---------------------------------------------------------------------------


def test_gateway_delivery_uses_the_same_seam_as_a_no_agent_job(monkeypatch):
    calls = {}

    def fake_deliver_result(job, content, adapters=None, loop=None, *, for_failure=False):
        calls.update(job=job, content=content, adapters=adapters, loop=loop)
        # No return = None = delivered, exactly the seam's success contract.

    monkeypatch.setattr(
        "cron.scheduler_delivery._deliver_result", fake_deliver_result
    )
    spec = ps.PollerSpec(
        name="release-watchdog",
        script=Path("/x.py"),
        interval_seconds=300,
        deliver="discord:1528031211736399892",
        legacy_job_id="9dfcaa5bad59",
    )
    adapters = object()

    assert ps.gateway_delivery(adapters, None)(spec, "digest") is None

    assert calls["job"] == {
        "id": "9dfcaa5bad59",
        "name": "release-watchdog",
        "deliver": "discord:1528031211736399892",
    }
    assert calls["content"] == "digest"
    assert calls["adapters"] is adapters


def test_a_secondary_profiles_predicate_uses_that_profiles_adapters():
    """Multiplex scope: ``runner.adapters`` is the LAUNCH profile's; a secondary profile's alert
    must leave through ITS adapter map, never the launch bot (gateway/AGENTS.md § Profile scope).
    A profile that exists with an EMPTY map keeps the empty map — the standalone path — rather
    than falling back to the launch bot, exactly like the cron ticker's ``tick_adapters``."""
    launch, primary, secondary = object(), object(), object()
    profile_adapters = {"builder": primary, "scout": secondary, "empty": {}}

    assert ps.adapters_for_profile("scout", profile_adapters, launch) is secondary
    assert ps.adapters_for_profile("builder", profile_adapters, launch) is primary
    assert ps.adapters_for_profile("empty", profile_adapters, launch) == {}
    assert ps.adapters_for_profile("unknown", profile_adapters, launch) is launch
    assert ps.adapters_for_profile(None, profile_adapters, launch) is launch
    assert ps.adapters_for_profile("scout", None, launch) is launch
