"""Pi-governance ceiling, override guard and tmpfs staging guard (D2 I4/I5/I6).

Behaviour contracts, not host facts: host readings are injected so the tests pass on a Pi,
a workstation and a CI runner alike.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import pi_governance

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "scripts" / "run_tests_parallel.py"


def test_default_workers_is_capped_at_two_on_a_pi_host() -> None:
    assert pi_governance.default_workers(cpus=4, env={}) == 2
    assert pi_governance.default_workers(cpus=2, env={}) == 2
    assert pi_governance.default_workers(cpus=4, env={"CI": "true"}) == 4
    assert pi_governance.default_workers(cpus=16, env={}) == 8
    assert pi_governance.default_workers(cpus=16, env={"CI": "true"}) == 16


def test_requested_jobs_are_clamped_to_the_pi_ceiling_with_one_note() -> None:
    jobs, note = pi_governance.resolve_jobs(4, cpus=4, env={}, mem_available=4_000_000, cpu_pressure=5.0)
    assert jobs == 2
    assert note is not None and "-j 4 clamped to 2" in note
    assert pi_governance.resolve_jobs(2, cpus=4, env={}) == (2, None)
    assert pi_governance.resolve_jobs(1, cpus=4, env={}) == (1, None)
    assert pi_governance.resolve_jobs(8, cpus=16, env={}) == (8, None)
    assert pi_governance.resolve_jobs(8, cpus=4, env={"CI": "1"}) == (8, None)


def test_override_requires_flag_ram_and_cpu_pressure() -> None:
    env = {"HERMES_TEST_JOBS_OVERRIDE": "1"}
    assert pi_governance.resolve_jobs(8, cpus=4, env=env, mem_available=1_500_000, cpu_pressure=30.0) == (8, None)

    # Missing flag: never honoured, whatever the host looks like.
    jobs, note = pi_governance.resolve_jobs(8, cpus=4, env={}, mem_available=4_000_000, cpu_pressure=1.0)
    assert jobs == 2 and note

    # Below the 1,500,000 kB floor.
    jobs, note = pi_governance.resolve_jobs(8, cpus=4, env=env, mem_available=1_499_999, cpu_pressure=1.0)
    assert jobs == 2 and note

    # Above the 30.0 PSI ceiling.
    jobs, note = pi_governance.resolve_jobs(8, cpus=4, env=env, mem_available=4_000_000, cpu_pressure=30.1)
    assert jobs == 2 and note


def test_missing_proc_readings_do_not_permit_the_override(monkeypatch) -> None:
    env = {"HERMES_TEST_JOBS_OVERRIDE": "1"}
    monkeypatch.setattr(pi_governance, "mem_available_kb", lambda *a, **k: None)
    monkeypatch.setattr(pi_governance, "cpu_pressure_some_avg10", lambda *a, **k: 1.0)
    assert pi_governance.jobs_override_allowed(env) is False

    monkeypatch.setattr(pi_governance, "mem_available_kb", lambda *a, **k: 4_000_000)
    monkeypatch.setattr(pi_governance, "cpu_pressure_some_avg10", lambda *a, **k: None)
    assert pi_governance.jobs_override_allowed(env) is False

    monkeypatch.setattr(pi_governance, "cpu_pressure_some_avg10", lambda *a, **k: 2.5)
    assert pi_governance.jobs_override_allowed(env) is True


def test_proc_probes_parse_the_real_proc_shapes(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:        8007332 kB\n"
        "MemAvailable:    4368308 kB\n"
        "SwapTotal:       8388604 kB\n"
        "SwapFree:        3209720 kB\n",
        encoding="utf-8",
    )
    assert pi_governance.mem_available_kb(str(meminfo)) == 4368308
    used_pct = pi_governance.swap_used_pct(str(meminfo))
    assert used_pct is not None and used_pct == pytest.approx(61.73, abs=0.01)

    pressure = tmp_path / "cpu-pressure"
    pressure.write_text(
        "some avg10=2.52 avg60=6.12 avg300=9.82 total=109028652408\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n",
        encoding="utf-8",
    )
    assert pi_governance.cpu_pressure_some_avg10(str(pressure)) == pytest.approx(2.52)
    assert pi_governance.cpu_pressure_some_avg10(str(tmp_path / "missing")) is None
    assert pi_governance.mem_available_kb(str(tmp_path / "missing")) is None


def test_tmpfs_guard_below_each_threshold_names_a_blocker() -> None:
    gib = 1024**3
    assert pi_governance.tmpfs_staging_blocker(
        mem_available=2_097_152, swap_pct=50.0, shm_free_bytes=gib
    ) is None

    assert "MemAvailable" in pi_governance.tmpfs_staging_blocker(
        mem_available=2_097_151, swap_pct=50.0, shm_free_bytes=gib
    )
    assert "MemAvailable" in pi_governance.tmpfs_staging_blocker(
        mem_available=None, swap_pct=50.0, shm_free_bytes=gib
    )
    assert "swap used" in pi_governance.tmpfs_staging_blocker(
        mem_available=4_000_000, swap_pct=95.0, shm_free_bytes=gib
    )
    assert "/dev/shm free" in pi_governance.tmpfs_staging_blocker(
        mem_available=4_000_000, swap_pct=50.0, shm_free_bytes=gib - 1
    )


@pytest.mark.platforms("linux")
def test_scratch_root_stages_in_dev_shm_only_while_the_guard_holds(monkeypatch) -> None:
    monkeypatch.setattr(pi_governance.os, "getuid", lambda: 1000)
    monkeypatch.setattr(pi_governance, "mem_available_kb", lambda *a, **k: 4_000_000)
    monkeypatch.setattr(pi_governance, "swap_used_pct", lambda *a, **k: 50.0)
    monkeypatch.setattr(pi_governance, "_shm_free_bytes", lambda *a, **k: 2 * 1024**3)

    assert pi_governance.scratch_root_path() == "/dev/shm/hermes-pytest-1000"

    # Low MemAvailable: falls back to the disk-backed /var/tmp root.
    monkeypatch.setattr(pi_governance, "mem_available_kb", lambda *a, **k: 2_097_151)
    assert pi_governance.scratch_root_path() == "/var/tmp/hermes-pytest-1000"

    # Swap near full refuses tmpfs even with RAM to spare (I6 no swap-on-disk).
    monkeypatch.setattr(pi_governance, "mem_available_kb", lambda *a, **k: 4_000_000)
    monkeypatch.setattr(pi_governance, "swap_used_pct", lambda *a, **k: 95.5)
    assert pi_governance.scratch_root_path() == "/var/tmp/hermes-pytest-1000"

    # /dev/shm too full refuses tmpfs.
    monkeypatch.setattr(pi_governance, "swap_used_pct", lambda *a, **k: 50.0)
    monkeypatch.setattr(pi_governance, "_shm_free_bytes", lambda *a, **k: 1024**3 - 1)
    assert pi_governance.scratch_root_path() == "/var/tmp/hermes-pytest-1000"


def test_pool_size_caps_the_shared_pool_on_a_pi_host(monkeypatch) -> None:
    assert pi_governance.pool_size(cpus=4, env={}) == 2
    assert pi_governance.pool_size(cpus=2, env={}) == 2
    assert pi_governance.pool_size(cpus=4, env={"CI": "1"}) == 4
    assert pi_governance.pool_size(cpus=16, env={}) == 16

    from scripts import worker_slots

    monkeypatch.setattr(pi_governance, "pool_size", lambda *a, **k: 2)
    assert worker_slots.pool_size() == 2


def test_current_cgroup_scope_names_the_leaf_unit(tmp_path: Path) -> None:
    cgroup = tmp_path / "cgroup"
    cgroup.write_text(
        "0::/user.slice/user-1000.slice/user@1000.service/app.slice/hermes-gateway.service\n",
        encoding="utf-8",
    )
    assert pi_governance.current_cgroup_scope(str(cgroup)) == "hermes-gateway.service"

    cgroup.write_text("0::/\n", encoding="utf-8")
    assert pi_governance.current_cgroup_scope(str(cgroup)) is None
    assert pi_governance.current_cgroup_scope(str(tmp_path / "missing")) is None


def test_runner_clamps_jobs_and_prints_the_note_on_a_pi_host(tmp_path: Path) -> None:
    """End-to-end: the runner's own clamp path prints one note and runs with -j 2."""
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    (probe_dir / "test_probe.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    wrapper = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('run_tests_parallel', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "mod.pi_governance.is_pi_host = lambda *a, **k: True\n"
        "mod.pi_governance.jobs_override_allowed = lambda *a, **k: False\n"
        "sys.argv = ['run_tests_parallel.py', '--paths', sys.argv[2], '-j', '8',\n"
        "            '--file-retries', '0', '--file-timeout', '30']\n"
        "raise SystemExit(mod.main())\n"
    )
    env = {k: v for k, v in os.environ.items()
           if k not in ("HERMES_TEST_WORKERS", "HERMES_TEST_JOBS_OVERRIDE", "CI")}
    env["HERMES_TEST_WORKER_SLOT"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", wrapper, str(RUNNER), str(probe_dir)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "clamped to 2" in output, output
    assert "with -j 2" in output or "-j 2" in output, output
