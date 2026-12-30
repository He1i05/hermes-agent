"""Acer test offload (D4): wrapper selection, fallback on unreachable/busy Acer, denials.

Hermetic: no ssh, no real acer-run, no network. The probe/exec seams are injected or
monkeypatched; the eligibility constants are the real ones from hermes_cli.kanban_acer_overflow.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from hermes_cli import kanban_acer_overflow as overflow_rules
from scripts import run_tests_acer as acer


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "scripts").mkdir(parents=True)
    (repo / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (repo / "tests" / "test_second.py").write_text("def test_two():\n    assert 1 + 1 == 2\n", encoding="utf-8")
    (repo / "scripts" / "tool.py").write_text("print('x')\n", encoding="utf-8")
    return repo


def _env(tmp_path: Path, **overrides) -> dict[str, str]:
    env = {
        "HERMES_TEST_ACER": "auto",
        "HERMES_KANBAN_WORKSPACE": str(tmp_path),
        "HERMES_PROFILE": "builder",
        "HERMES_KANBAN_TASK": "t_card",
        "HERMES_TEST_ACER_BIN": sys.executable,
    }
    env.update(overrides)
    return {k: v for k, v in env.items() if v is not None}


class _Recorder:
    """Records every acer-run argv and replays scripted (rc, output, elapsed) results."""

    def __init__(self, responses=None):
        self.calls: list[tuple[list[str], float]] = []
        self._responses = list(responses or [])

    def __call__(self, argv: list[str], timeout: float) -> tuple[int, str, float]:
        self.calls.append((argv, timeout))
        if self._responses:
            return self._responses.pop(0)
        return 0, "pytest 9.1.1\n", 0.2


def _session(tmp_path, repo, *, probe=None, responses=None, mode="auto", env=None, timeout=600.0):
    rec = _Recorder(responses)
    probe_result = probe if probe is not None else acer.ProbeResult(available=True, endpoint="lan", mem_avail_mb=5000)
    session = acer.AcerOffloadSession(
        repo,
        mode,
        timeout=timeout,
        env=env if env is not None else _env(tmp_path),
        probe_fn=lambda: probe_result,
        run_fn=rec,
    )
    return session, rec


# ---------------------------------------------------------------------------
# mode / timeout / binary resolution
# ---------------------------------------------------------------------------


def test_acer_mode_normalizes_env():
    assert acer.acer_mode({}) == "off"
    assert acer.acer_mode({"HERMES_TEST_ACER": "off"}) == "off"
    assert acer.acer_mode({"HERMES_TEST_ACER": " AUTO "}) == "auto"
    assert acer.acer_mode({"HERMES_TEST_ACER": "require"}) == "require"
    assert acer.acer_mode({"HERMES_TEST_ACER": "yes"}) == "off"


def test_acer_timeout_env():
    assert acer.acer_timeout({}) == acer.DEFAULT_TIMEOUT_SECONDS
    assert acer.acer_timeout({"HERMES_TEST_ACER_TIMEOUT": "180"}) == 180.0
    assert acer.acer_timeout({"HERMES_TEST_ACER_TIMEOUT": "0"}) == acer.DEFAULT_TIMEOUT_SECONDS
    assert acer.acer_timeout({"HERMES_TEST_ACER_TIMEOUT": "soon"}) == acer.DEFAULT_TIMEOUT_SECONDS


def test_acer_bin_override_requires_executable(tmp_path):
    assert acer.acer_bin({"HERMES_TEST_ACER_BIN": str(tmp_path / "missing")}) is None
    assert acer.acer_bin({"HERMES_TEST_ACER_BIN": sys.executable}) == sys.executable
    assert acer.acer_bin({"PATH": str(tmp_path)}) is None


# ---------------------------------------------------------------------------
# probe: reachable / busy / unreachable / malformed
# ---------------------------------------------------------------------------


def _fake_status(monkeypatch, *, returncode=0, stdout="", raises=None):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        if raises is not None:
            raise raises
        return subprocess.CompletedProcess(argv, returncode, stdout=stdout, stderr="")

    monkeypatch.setattr(acer.subprocess, "run", fake_run)
    return calls


def test_probe_healthy_reports_endpoint_and_sample(monkeypatch):
    stdout = (
        '{"endpoint": "lan", "active_units": "", "lock_free": "yes", "lease_active": "no",'
        ' "load": "0.08 0.06 0.05", "mem_avail_mb": "5978"}'
    )
    calls = _fake_status(monkeypatch, stdout=stdout)
    result = acer.acer_probe({"HERMES_TEST_ACER_BIN": sys.executable})
    assert result.available is True and result.reason == ""
    assert result.endpoint == "lan" and result.mem_avail_mb == 5978
    assert calls[0][0] == [sys.executable, "status", "--json"]
    assert calls[0][1]["timeout"] == acer.PROBE_TIMEOUT_SECONDS


def test_probe_idle_host_with_sudo_blocked_lock_free_is_available(monkeypatch):
    """Live idle Acer shape (2026-12-29): lock_free=no because status's sudo -n flock is
    refused under NoNewPrivileges; active_units empty + lease_active=no means available."""
    stdout = (
        '{"endpoint": "lan", "active_units": "", "lock_free": "no", "lease_active": "no",'
        ' "load": "0.49 0.68 0.89", "mem_avail_mb": "5901"}'
    )
    _fake_status(monkeypatch, stdout=stdout)
    result = acer.acer_probe({"HERMES_TEST_ACER_BIN": sys.executable})
    assert result.available is True and result.reason == ""
    assert result.endpoint == "lan" and result.mem_avail_mb == 5901


def test_probe_lease_held_is_not_blocking(monkeypatch):
    stdout = (
        '{"endpoint": "tunnel", "active_units": "", "lock_free": "no", "lease_active": "yes",'
        ' "load": "0.1 0.1 0.1", "mem_avail_mb": "4000"}'
    )
    _fake_status(monkeypatch, stdout=stdout)
    result = acer.acer_probe({"HERMES_TEST_ACER_BIN": sys.executable})
    assert result.available is True and result.lease_active == "yes"


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"returncode": 69}, "acer-unreachable"),
        ({"raises": subprocess.TimeoutExpired(["acer-run"], 4)}, "acer-probe-timeout"),
        ({"stdout": "not json"}, "acer-probe-invalid"),
        ({"stdout": '{"active_units": "hermes-job-abc.service", "lock_free": "yes", "lease_active": "no"}'}, "acer-busy"),
    ],
)
def test_probe_unavailable_paths(monkeypatch, kwargs, reason):
    _fake_status(monkeypatch, **kwargs)
    result = acer.acer_probe({"HERMES_TEST_ACER_BIN": sys.executable})
    assert result.available is False
    assert result.reason == reason


def test_probe_missing_binary_is_unavailable(tmp_path):
    result = acer.acer_probe({"HERMES_TEST_ACER_BIN": str(tmp_path / "no-such-acer-run")})
    assert result.available is False and result.reason == "acer-run-missing"


# ---------------------------------------------------------------------------
# run-level eligibility
# ---------------------------------------------------------------------------


def test_run_eligibility_opt_out_default(tmp_path):
    repo = _repo(tmp_path)
    ok, reason = acer.run_eligibility(repo, {})
    assert (ok, reason) == (False, "acer-off")


def test_run_eligibility_role_allowlist(tmp_path):
    repo = _repo(tmp_path)
    for role in ("builder", "scout", "reviewer"):
        ok, reason = acer.run_eligibility(repo, _env(tmp_path, HERMES_PROFILE=role))
        assert (ok, reason) == (True, ""), role
    # An unset profile is an explicit operator run (HERMES_TEST_ACER is already set).
    assert acer.run_eligibility(repo, _env(tmp_path, HERMES_PROFILE=None)) == (True, "")
    for role in ("wiki-keeper", "default", "acer-worker", "other"):
        ok, reason = acer.run_eligibility(repo, _env(tmp_path, HERMES_PROFILE=role))
        assert (ok, reason) == (False, f"role-{role}"), role


def _drop_workspace(repo: Path, env: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in env.items() if k != "HERMES_KANBAN_WORKSPACE"}


def _drop_tests(repo: Path, env: dict[str, str]) -> dict[str, str]:
    shutil.rmtree(repo / "tests")
    return env


def _add_hermes_dir(repo: Path, env: dict[str, str]) -> dict[str, str]:
    (repo / ".hermes").mkdir()
    (repo / ".hermes" / "config.yaml").write_text("model: x\n", encoding="utf-8")
    return env


def _add_hermes_shims(repo: Path, env: dict[str, str]) -> dict[str, str]:
    shim = repo / ".hermes" / "bin"
    shim.mkdir(parents=True)
    for name in ("hermes", "hermes-acp"):
        (shim / name).write_text("#!/bin/sh\nexec hermes \"$@\"\n", encoding="utf-8")
    return env


def _add_dotenv(repo: Path, env: dict[str, str]) -> dict[str, str]:
    (repo / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
    return env


_DENIAL_CASES = {
    "not-scratch": (_drop_workspace, "not-scratch"),
    "not-tests-root": (_drop_tests, "not-tests-root"),
    "secret-dir:.hermes": (_add_hermes_dir, "secret-dir:.hermes"),
    "secret-file:.env": (_add_dotenv, "secret-file:.env"),
}


@pytest.mark.parametrize("case", sorted(_DENIAL_CASES))
def test_run_eligibility_denials(tmp_path, case):
    repo = _repo(tmp_path)
    mutate, reason = _DENIAL_CASES[case]
    assert acer.run_eligibility(repo, mutate(repo, _env(tmp_path))) == (False, reason)


def test_run_eligibility_allows_checkout_with_only_launcher_shims(tmp_path):
    """The git-ignored `.hermes/bin/{hermes,hermes-acp}` shim dir is not a secret checkout."""
    repo = _repo(tmp_path)
    env = _add_hermes_shims(repo, _env(tmp_path))
    assert acer.run_eligibility(repo, env) == (True, "")


@pytest.mark.parametrize(
    "extra", [".hermes/.env", ".hermes/config.yaml", ".hermes/auth.json", ".hermes/bin/other-tool"]
)
def test_run_eligibility_denies_hermes_dir_beyond_launcher_shims(tmp_path, extra):
    repo = _repo(tmp_path)
    env = _add_hermes_shims(repo, _env(tmp_path))
    target = repo / extra
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("K=V\n", encoding="utf-8")
    assert acer.run_eligibility(repo, env) == (False, "secret-dir:.hermes")


def test_run_eligibility_denies_symlinked_hermes_dir(tmp_path):
    repo = _repo(tmp_path)
    real_home = tmp_path / "real-hermes-home"
    real_home.mkdir()
    (repo / ".hermes").symlink_to(real_home)
    assert acer.run_eligibility(repo, _env(tmp_path)) == (False, "secret-dir:.hermes")


# ---------------------------------------------------------------------------
# per-file eligibility: deny tokens, tests-only
# ---------------------------------------------------------------------------


def test_deny_token_list_is_single_sourced_with_all_eighteen_entries():
    assert len(overflow_rules._DENY_TOKENS) == 18
    assert overflow_rules._ALLOWED_ROLES == frozenset({"builder", "scout", "reviewer"})
    assert overflow_rules._MARKER_ELIGIBLE == "ACER-ELIGIBLE: yes"


@pytest.mark.parametrize("token", overflow_rules._DENY_TOKENS)
def test_eligible_file_refuses_every_deny_token(tmp_path, token):
    repo = _repo(tmp_path)
    target = repo / "tests" / "test_tok.py"
    target.write_text(f"# mention {token} in a test\n", encoding="utf-8")
    assert acer.acer_eligible_file(target, repo) == (False, f"deny-token:{token}")


def test_eligible_file_refuses_marker_plus_deny_token(tmp_path):
    repo = _repo(tmp_path)
    target = repo / "tests" / "test_mixed.py"
    target.write_text("# ACER-ELIGIBLE: yes\n# runs systemctl --user\n", encoding="utf-8")
    assert acer.acer_eligible_file(target, repo) == (False, "deny-token:systemctl")


def test_eligible_file_refuses_deny_token_in_path(tmp_path):
    repo = _repo(tmp_path)
    target = repo / "tests" / "wiki_index" / "test_x.py"
    target.parent.mkdir(parents=True)
    target.write_text("def test_x():\n    assert True\n", encoding="utf-8")
    assert acer.acer_eligible_file(target, repo) == (False, "deny-token:wiki_index")


def test_eligible_file_refuses_outside_tests_and_missing_and_accepts_clean(tmp_path):
    repo = _repo(tmp_path)
    assert acer.acer_eligible_file(repo / "scripts" / "tool.py", repo) == (False, "outside-tests")
    outside = tmp_path / "other.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    assert acer.acer_eligible_file(outside, repo) == (False, "outside-tests")
    assert acer.acer_eligible_file(repo / "tests" / "test_missing.py", repo) == (False, "unreadable")
    assert acer.acer_eligible_file(repo / "tests" / "test_ok.py", repo) == (True, "")


# ---------------------------------------------------------------------------
# session: wrapper selection, prepare once, remote output shape
# ---------------------------------------------------------------------------


def test_session_runs_eligible_file_on_acer(tmp_path):
    repo = _repo(tmp_path)
    session, rec = _session(tmp_path, repo, responses=[(0, "pytest 9.1.1\n", 0.3), (0, "5 passed in 1.0s\n", 1.4)])
    attempt = session.attempt_file(repo / "tests" / "test_ok.py", ["-q", "-k", "a and b"], file_timeout=90.0)

    assert attempt.where == "acer" and attempt.rc == 0
    assert "5 passed in 1.0s" in attempt.output
    assert (session.offloaded, session.fallback) == (1, 0)
    assert len(rec.calls) == 2

    prepare_argv, _prepare_timeout = rec.calls[0]
    assert prepare_argv[:3] == [sys.executable, "exec", "--require-acer"]
    assert ["--workdir-name", "hermes-tests-t_card"] == prepare_argv[3:5]
    assert ["--sync-dir", str(repo)] == prepare_argv[-4:-2]
    assert prepare_argv[-2] == "--"
    assert "uv sync --frozen --group dev --group test --python 3.14" in prepare_argv[-1]

    file_argv, file_timeout = rec.calls[1]
    assert "--require-acer" in file_argv and "--wait-lock" in file_argv
    assert file_argv[file_argv.index("--wait-lock") + 1] == "0"
    assert file_argv[file_argv.index("--memory-mb") + 1] == "3584"
    assert file_argv[file_argv.index("--cpu-quota") + 1] == "150"
    assert file_argv[file_argv.index("--tasks-max") + 1] == "256"
    assert file_argv[file_argv.index("--nice") + 1] == "10"
    assert file_argv[file_argv.index("--io-weight") + 1] == "100"
    assert file_argv[file_argv.index("--timeout") + 1] == "90"
    payload = file_argv[-1]
    assert payload.startswith("cd /srv/hermes-work/named/hermes-tests-t_card && TZ=UTC ")
    assert ".venv/bin/python -m pytest tests/test_ok.py -q -k 'a and b'" in payload
    assert "--sync-back" not in file_argv and "--pass-env" not in file_argv
    assert file_timeout == 90.0 + 150.0


def test_session_prepare_runs_once_for_the_runner(tmp_path):
    repo = _repo(tmp_path)
    session, rec = _session(tmp_path, repo)
    assert session.attempt_file(repo / "tests" / "test_ok.py", []).where == "acer"
    assert session.attempt_file(repo / "tests" / "test_second.py", []).where == "acer"
    # 1 prepare + 1 exec per file
    assert len(rec.calls) == 3
    assert sum(1 for argv, _ in rec.calls if "--sync-dir" in argv) == 1
    assert (session.offloaded, session.fallback) == (2, 0)


def test_session_offloads_checkout_with_launcher_shims(tmp_path):
    repo = _repo(tmp_path)
    _add_hermes_shims(repo, _env(tmp_path))
    session, _rec = _session(tmp_path, repo)
    attempt = session.attempt_file(repo / "tests" / "test_ok.py", [])
    assert attempt.where == "acer"
    assert (session.offloaded, session.fallback) == (1, 0)


def test_session_serializes_concurrent_remote_files_within_one_runner(tmp_path):
    """-j N files take turns on the Acer: the runner's own threads never race the admission lock
    (a race would make the loser hit exit 75 and latch acer-busy for the whole run)."""
    repo = _repo(tmp_path)
    in_exec = threading.Event()
    release = threading.Event()
    second_started = threading.Event()
    state = {"now": 0, "max": 0, "execs": 0}
    guard = threading.Lock()

    def run_fn(argv, timeout):
        if "--sync-dir" in argv:
            return 0, "pytest 9.1.1\n", 0.01
        with guard:
            state["now"] += 1
            state["execs"] += 1
            state["max"] = max(state["max"], state["now"])
        in_exec.set()
        release.wait(5.0)
        with guard:
            state["now"] -= 1
        return 0, "1 passed in 0.1s\n", 0.1

    session = acer.AcerOffloadSession(
        repo,
        "auto",
        env=_env(tmp_path),
        probe_fn=lambda: acer.ProbeResult(available=True, endpoint="lan"),
        run_fn=run_fn,
    )
    results: dict[str, acer.AcerAttempt] = {}

    def _run(name: str, path: Path) -> None:
        results[name] = session.attempt_file(path, [])

    def _run_second() -> None:
        second_started.set()
        _run("b", repo / "tests" / "test_second.py")

    first = threading.Thread(target=_run, args=("a", repo / "tests" / "test_ok.py"))
    second = threading.Thread(target=_run_second)
    first.start()
    assert in_exec.wait(5.0), "first remote exec never started"
    second.start()
    assert second_started.wait(5.0)
    # While file a is on the Acer, the session's remote lock is held, so file b cannot enter.
    assert session._remote_lock.locked()
    assert state["execs"] == 1
    release.set()
    first.join(5.0)
    second.join(5.0)
    assert not first.is_alive() and not second.is_alive()
    assert state["max"] == 1 and state["execs"] == 2
    assert [r.where for r in results.values()] == ["acer", "acer"]
    assert (session.offloaded, session.fallback) == (2, 0)


def test_session_workdir_without_task_uses_pid(tmp_path):
    repo = _repo(tmp_path)
    session, _ = _session(tmp_path, repo, env=_env(tmp_path, HERMES_KANBAN_TASK=None))
    assert session.workdir_name == f"hermes-tests-{os.getpid()}"


def test_session_remote_test_failure_is_not_an_offload_fallback(tmp_path):
    repo = _repo(tmp_path)
    session, rec = _session(
        tmp_path, repo, responses=[(0, "pytest 9.1.1\n", 0.2), (1, "1 failed, 2 passed in 0.4s\n", 0.9)]
    )
    attempt = session.attempt_file(repo / "tests" / "test_ok.py", [])
    assert attempt.where == "acer" and attempt.rc == 1
    assert "1 failed" in attempt.output
    assert (session.offloaded, session.fallback) == (1, 0)
    assert len(rec.calls) == 2


# ---------------------------------------------------------------------------
# session: bounded Pi-local fallback paths
# ---------------------------------------------------------------------------


def test_session_unreachable_probe_falls_back_locally(tmp_path, capsys):
    repo = _repo(tmp_path)
    probe = acer.ProbeResult(available=False, reason="acer-unreachable")
    session, rec = _session(tmp_path, repo, probe=probe)
    attempt = session.attempt_file(repo / "tests" / "test_ok.py", [])
    assert attempt.where == "pi-local" and attempt.reason == "acer-unreachable"
    assert (session.offloaded, session.fallback) == (0, 1)
    assert rec.calls == []  # no prepare, no remote exec
    assert "note: acer offload skipped (acer-unreachable) for tests/test_ok.py; running locally" in capsys.readouterr().out
    # The reason is latched: a second file falls back without any remote attempt.
    second = session.attempt_file(repo / "tests" / "test_second.py", [])
    assert second.where == "pi-local" and second.reason == "acer-unreachable"
    assert rec.calls == [] and session.fallback == 2


def test_session_busy_probe_falls_back_locally(tmp_path):
    repo = _repo(tmp_path)
    probe = acer.ProbeResult(available=False, reason="acer-busy", active_units="hermes-job-x.service")
    session, rec = _session(tmp_path, repo, probe=probe)
    attempt = session.attempt_file(repo / "tests" / "test_ok.py", [])
    assert attempt.where == "pi-local" and attempt.reason == "acer-busy"
    assert rec.calls == [] and session.fallback == 1


def test_session_lock_contention_75_falls_back_and_latches(tmp_path, capsys):
    repo = _repo(tmp_path)
    session, rec = _session(
        tmp_path, repo, responses=[(0, "pytest 9.1.1\n", 0.2), (75, "acer-run: lock contention: busy\n", 0.5)]
    )
    first = session.attempt_file(repo / "tests" / "test_ok.py", [])
    assert first.where == "pi-local" and first.reason == "acer-busy"
    second = session.attempt_file(repo / "tests" / "test_second.py", [])
    assert second.where == "pi-local" and second.reason == "acer-busy"
    assert len(rec.calls) == 2  # prepare + one busy exec; no second remote exec
    assert session.fallback == 2 and session.offloaded == 0
    assert "acer offload skipped (acer-busy)" in capsys.readouterr().out


def test_session_timeout_124_falls_back(tmp_path):
    repo = _repo(tmp_path)
    session, _ = _session(tmp_path, repo, responses=[(0, "pytest 9.1.1\n", 0.2), (124, "(timed out)\n", 60.0)])
    attempt = session.attempt_file(repo / "tests" / "test_ok.py", [])
    assert attempt.where == "pi-local" and attempt.reason == "acer-timeout"
    assert session.fallback == 1 and session.offloaded == 0


@pytest.mark.parametrize(
    ("rc", "output"),
    [
        (1, "Traceback...\nModuleNotFoundError: No module named pytest\n"),
        (1, "bash: line 1: .venv/bin/python: No such file or directory\nNo module named 'pytest'\n"),
        (127, "python: command not found\n"),
        (255, "ssh: connect to host 192.168.8.231 port 22: No route to host\n"),
        (125, "Failed to start transient service unit\n"),
    ],
)
def test_session_remote_interpreter_or_transport_errors_fall_back(tmp_path, rc, output):
    repo = _repo(tmp_path)
    session, _ = _session(tmp_path, repo, responses=[(0, "pytest 9.1.1\n", 0.2), (rc, output, 0.5)])
    attempt = session.attempt_file(repo / "tests" / "test_ok.py", [])
    assert attempt.where == "pi-local"
    assert attempt.reason in {"acer-interpreter", "acer-unreachable", "acer-remote-error"}
    assert session.fallback == 1 and session.offloaded == 0


def test_session_sync_failure_falls_back_once(tmp_path):
    repo = _repo(tmp_path)
    session, rec = _session(tmp_path, repo, responses=[(1, "rsync push failed: connection lost\n", 1.0)])
    first = session.attempt_file(repo / "tests" / "test_ok.py", [])
    assert first.where == "pi-local" and first.reason == "acer-sync-failed"
    second = session.attempt_file(repo / "tests" / "test_second.py", [])
    assert second.where == "pi-local" and second.reason == "acer-sync-failed"
    assert len(rec.calls) == 1  # the failed prepare is cached for the run


def test_session_never_retries_the_remote_path_for_the_same_file(tmp_path):
    repo = _repo(tmp_path)
    session, rec = _session(tmp_path, repo, responses=[(0, "pytest 9.1.1\n", 0.2), (1, "1 failed in 0.1s\n", 0.4)])
    first = session.attempt_file(repo / "tests" / "test_ok.py", [])
    assert first.where == "acer" and first.rc == 1
    second = session.attempt_file(repo / "tests" / "test_ok.py", [])
    assert second.where == "pi-local" and second.reason == "acer-retry"
    assert len(rec.calls) == 2  # prepare + one remote run


def test_session_ineligible_file_falls_back_before_probe_or_sync(tmp_path):
    repo = _repo(tmp_path)
    target = repo / "tests" / "test_touchy.py"
    target.write_text("# calls systemctl --user status\n", encoding="utf-8")
    session, rec = _session(tmp_path, repo)
    attempt = session.attempt_file(target, [])
    assert attempt.where == "pi-local" and attempt.reason == "deny-token:systemctl"
    assert rec.calls == [] and session.fallback == 1


def test_session_role_and_scratch_denials_fall_back_without_probe(tmp_path):
    repo = _repo(tmp_path)
    probed = []
    session = acer.AcerOffloadSession(
        repo,
        "auto",
        env=_env(tmp_path, HERMES_PROFILE="wiki-keeper"),
        probe_fn=lambda: probed.append(True) or acer.ProbeResult(available=True),
        run_fn=_Recorder(),
    )
    attempt = session.attempt_file(repo / "tests" / "test_ok.py", [])
    assert attempt.where == "pi-local" and attempt.reason == "role-wiki-keeper"
    assert probed == []

    no_ws = acer.AcerOffloadSession(
        repo, "auto", env=_env(tmp_path, HERMES_KANBAN_WORKSPACE=None), probe_fn=lambda: acer.ProbeResult(available=True)
    )
    attempt = no_ws.attempt_file(repo / "tests" / "test_ok.py", [])
    assert attempt.where == "pi-local" and attempt.reason == "not-scratch"


def test_session_require_mode_refuses_local_fallback(tmp_path):
    repo = _repo(tmp_path)
    probe = acer.ProbeResult(available=False, reason="acer-unreachable")
    session, rec = _session(tmp_path, repo, probe=probe, mode="require")
    attempt = session.attempt_file(repo / "tests" / "test_ok.py", [])
    assert attempt.where == "acer-required"
    assert attempt.rc == acer.REQUIRE_EXIT == 69
    assert "HERMES_TEST_ACER=require" in attempt.output and "acer-unreachable" in attempt.output
    assert session.required_failure is True and session.fallback == 1
    assert rec.calls == []


def test_session_require_mode_ineligible_file_exits_69(tmp_path):
    repo = _repo(tmp_path)
    target = repo / "tests" / "test_touchy.py"
    target.write_text("# mentions systemd\n", encoding="utf-8")
    session, rec = _session(tmp_path, repo, mode="require")
    attempt = session.attempt_file(target, [])
    assert attempt.where == "acer-required" and attempt.rc == 69
    assert session.required_failure is True and rec.calls == []


def test_session_cleanup_removes_named_workdir_only_after_prepare(tmp_path):
    repo = _repo(tmp_path)
    session, rec = _session(tmp_path, repo)
    assert session.attempt_file(repo / "tests" / "test_ok.py", []).where == "acer"
    session.cleanup()
    cleanup_argv, cleanup_timeout = rec.calls[-1]
    assert cleanup_argv[:3] == [sys.executable, "exec", "--require-acer"]
    assert cleanup_argv[-2:] == ["--", "rm -rf /srv/hermes-work/named/hermes-tests-t_card"]
    assert cleanup_timeout > acer.CLEANUP_TIMEOUT_SECONDS

    probe = acer.ProbeResult(available=False, reason="acer-unreachable")
    idle, idle_rec = _session(tmp_path, repo, probe=probe)
    assert idle.attempt_file(repo / "tests" / "test_ok.py", []).where == "pi-local"
    idle.cleanup()
    assert idle_rec.calls == []


# ---------------------------------------------------------------------------
# preflight (require mode gate in run_tests_parallel.main)
# ---------------------------------------------------------------------------


def test_preflight_modes(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    assert acer.preflight("off", repo, _env(tmp_path))[:2] == (False, "acer-off")

    probe = acer.ProbeResult(available=True, endpoint="lan")
    monkeypatch.setattr(acer, "acer_probe", lambda env=None: probe)
    ok, reason, returned = acer.preflight("auto", repo, _env(tmp_path))
    assert (ok, reason, returned) == (True, "", probe)
    assert acer.preflight("require", repo, _env(tmp_path)) == (True, "", probe)

    busy = acer.ProbeResult(available=False, reason="acer-busy")
    monkeypatch.setattr(acer, "acer_probe", lambda env=None: busy)
    assert acer.preflight("require", repo, _env(tmp_path)) == (False, "acer-busy", busy)

    def _forbidden(env=None):
        raise AssertionError("probe must not run when run eligibility already denies")

    monkeypatch.setattr(acer, "acer_probe", _forbidden)
    assert acer.preflight("auto", repo, _env(tmp_path, HERMES_PROFILE="wiki-keeper")) == (
        False,
        "role-wiki-keeper",
        None,
    )


def test_start_session_returns_none_when_off(tmp_path):
    assert acer.start_session("off", _repo(tmp_path), _env(tmp_path)) is None


def test_start_session_require_raises_69_when_unavailable(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        acer, "acer_probe", lambda env=None: acer.ProbeResult(available=False, reason="acer-unreachable")
    )
    with pytest.raises(SystemExit) as excinfo:
        acer.start_session("require", _repo(tmp_path), _env(tmp_path))
    assert excinfo.value.code == acer.REQUIRE_EXIT == 69
    assert "Acer offload unavailable (acer-unreachable)" in capsys.readouterr().err


def test_start_session_auto_returns_session_with_the_preflight_probe(tmp_path, monkeypatch):
    probe = acer.ProbeResult(available=True, endpoint="lan")
    monkeypatch.setattr(acer, "acer_probe", lambda env=None: probe)
    session = acer.start_session("auto", _repo(tmp_path), _env(tmp_path))
    assert session is not None and session.mode == "auto"


def test_session_reuses_the_preflight_probe(tmp_path):
    repo = _repo(tmp_path)
    called = []

    def _probe(env=None):
        called.append(1)
        return acer.ProbeResult(available=True, endpoint="lan")

    session = acer.AcerOffloadSession(
        repo,
        "auto",
        env=_env(tmp_path),
        probe_fn=_probe,
        run_fn=_Recorder(),
        initial_probe=acer.ProbeResult(available=True, endpoint="lan"),
    )
    assert session.attempt_file(repo / "tests" / "test_ok.py", []).where == "acer"
    assert called == []
