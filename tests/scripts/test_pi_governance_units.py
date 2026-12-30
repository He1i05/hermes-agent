"""scripts/pi_governance_units.sh apply/revert behaviour, hermetically (D2 I1/I2/I3/I6/I12).

A fake HOME keeps the user unit directory in tmp_path; stub systemctl/swapon binaries record
every call so the tests assert the exact staged values, idempotence, rollback and that the
script never restarts hermes-gateway.
"""

from __future__ import annotations

import os
import subprocess
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("posix")

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "pi_governance_units.sh"


def _stub(bin_dir: Path, name: str, body: str) -> None:
    path = bin_dir / name
    path.write_text("#!/usr/bin/env bash\n" + textwrap.dedent(body), encoding="utf-8")
    path.chmod(0o755)


def _run(tmp_path: Path, *args: str, controllers: str = "cpu pids\n",
         swapon_out: str = "/dev/zram0 partition 8G 4.9G 100\n") -> subprocess.CompletedProcess:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "systemctl.log"
    _stub(bin_dir, "systemctl", f"""
        echo "$*" >> {str(log)!r}
        case "$*" in
          *"show -p MainPID"*) echo 0 ;;
          *"show hermes-gateway.service"*) echo "DropInPaths=" ;;
        esac
        exit 0
    """)
    _stub(bin_dir, "swapon", f"""
        printf '%b' {swapon_out!r}
    """)
    controllers_file = tmp_path / "cgroup.controllers"
    controllers_file.write_text(controllers, encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = os.environ.copy()  # keeps the isolated HERMES_HOME the conftest fixture set
    env.update({
        "HOME": str(home),
        "PATH": f"{bin_dir}:{env.get('PATH', '/usr/bin:/bin')}",
        "STUB_LOG": str(log),
        "STUB_SWAPON": swapon_out,
        "PI_GOVERNANCE_CONTROLLERS_FILE": str(controllers_file),
        "FIRECRAWL_COMPOSE_FILE": str(tmp_path / "firecrawl" / "docker-compose.yaml"),
    })
    env.pop("XDG_CONFIG_HOME", None)
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _unit_dir(tmp_path: Path) -> Path:
    return tmp_path / "home" / ".config" / "systemd" / "user"


def test_apply_installs_exact_d2_values_idempotently_and_never_restarts(tmp_path: Path) -> None:
    first = _run(tmp_path, "--apply")
    assert first.returncode == 0, first.stdout + first.stderr
    second = _run(tmp_path, "--apply")
    assert second.returncode == 0, second.stdout + second.stderr

    units = _unit_dir(tmp_path)
    workers = (units / "hermes-workers.slice").read_text(encoding="utf-8")
    tests_slice = (units / "hermes-tests.slice").read_text(encoding="utf-8")
    gateway = (units / "hermes-gateway.service.d" / "10-pi-governance.conf").read_text(encoding="utf-8")

    for line in ("CPUWeight=50", "CPUQuota=250%", "TasksMax=2048"):
        assert line in workers, workers
    for line in ("CPUWeight=25", "CPUQuota=150%", "TasksMax=1024"):
        assert line in tests_slice, tests_slice
    for line in ("CPUWeight=800", "CPUQuota=200%", "TasksMax=512", "Nice=0"):
        assert line in gateway, gateway

    # Deferred memory/io drop-ins are not installed without --with-memory-io.
    assert not (units / "hermes-workers.slice.d" / "20-memory-io.conf").exists()
    assert not (units / "hermes-gateway.service.d" / "20-pi-governance-memory-io.conf").exists()

    log = (tmp_path / "systemctl.log").read_text(encoding="utf-8")
    assert log.count("--user daemon-reload") == 2, log
    assert "restart" not in log, log
    assert "I6 ok" in first.stdout, first.stdout


def test_with_memory_io_refuses_until_memory_and_io_are_delegated(tmp_path: Path) -> None:
    refused = _run(tmp_path, "--apply", "--with-memory-io", controllers="cpu pids\n")
    assert refused.returncode != 0
    assert "missing: memory io" in refused.stderr, refused.stderr
    assert not (_unit_dir(tmp_path) / "hermes-gateway.service.d" / "20-pi-governance-memory-io.conf").exists()

    accepted = _run(tmp_path, "--apply", "--with-memory-io", controllers="cpu pids memory io\n")
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr

    units = _unit_dir(tmp_path)
    workers = (units / "hermes-workers.slice.d" / "20-memory-io.conf").read_text(encoding="utf-8")
    tests_slice = (units / "hermes-tests.slice.d" / "20-memory-io.conf").read_text(encoding="utf-8")
    gateway = (units / "hermes-gateway.service.d" / "20-pi-governance-memory-io.conf").read_text(
        encoding="utf-8"
    )
    for line in ("MemoryHigh=3072M", "MemoryMax=4096M", "IOWeight=50"):
        assert line in workers, workers
    for line in ("MemoryHigh=1024M", "MemoryMax=2048M", "IOWeight=25"):
        assert line in tests_slice, tests_slice
    for line in ("MemoryHigh=1200M", "MemoryMax=2048M", "IOWeight=300"):
        assert line in gateway, gateway


def test_revert_removes_units_and_drop_ins_idempotently(tmp_path: Path) -> None:
    applied = _run(tmp_path, "--apply", "--with-memory-io", controllers="cpu pids memory io\n")
    assert applied.returncode == 0, applied.stdout + applied.stderr

    first = _run(tmp_path, "--revert")
    assert first.returncode == 0, first.stdout + first.stderr
    second = _run(tmp_path, "--revert")
    assert second.returncode == 0, second.stdout + second.stderr

    units = _unit_dir(tmp_path)
    for rel in (
        "hermes-workers.slice",
        "hermes-tests.slice",
        "hermes-gateway.service.d/10-pi-governance.conf",
        "hermes-workers.slice.d/20-memory-io.conf",
        "hermes-tests.slice.d/20-memory-io.conf",
        "hermes-gateway.service.d/20-pi-governance-memory-io.conf",
    ):
        assert not (units / rel).exists(), rel
    assert not (units / "hermes-workers.slice.d").exists()

    log = (tmp_path / "systemctl.log").read_text(encoding="utf-8")
    assert log.count("--user revert hermes-gateway.service") >= 1, log
    assert "restart" not in log, log


def test_post_check_fails_when_swap_is_not_zram_only(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        "--apply",
        swapon_out="/dev/zram0 partition 8G 4.9G 100\n/dev/sdb1 partition 100G 0B -2\n",
    )
    assert result.returncode != 0
    assert "no-swap-on-disk" in result.stderr, result.stderr


def test_print_root_commands_ships_the_exact_operator_commands(tmp_path: Path) -> None:
    """I7/U1 block matches the U1 gate packet (t_1e9c6c41); I9/U3 RabbitMQ block is unchanged."""
    result = _run(tmp_path, "--print-root-commands")
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout

    # I7/U1 boot step comes first: DTB cgroup_disable=memory -> append cgroup_enable=memory to
    # cmdline.txt, backed up under /root/u1-gate-backup/, then reboot.
    assert "cgroup_disable=memory" in out, out
    assert "cgroup_enable=memory" in out, out
    assert "/boot/firmware/cmdline.txt" in out, out
    assert "/root/u1-gate-backup/boot_firmware_cmdline.txt.orig" in out, out
    assert "systemctl reboot" in out, out
    assert out.index("tee -a /boot/firmware/cmdline.txt") < out.index("90-hermes-delegate.conf"), out

    # Instance drop-in with cpuset, not the old template-wide drop-in.
    assert "/etc/systemd/system/user@1000.service.d/90-hermes-delegate.conf" in out, out
    assert "Delegate=cpu cpuset io memory pids" in out, out
    assert "Delegate=cpu memory pids io" not in out, out
    assert "tee /etc/systemd/system/user@.service.d/20-hermes-io.conf" not in out, out
    assert "sudo systemctl daemon-reload" in out, out
    assert "systemctl restart user@1000.service" in out, out

    # The slice accounting drop-in is NOT needed (systemd auto-enables controllers).
    assert "tee /etc/systemd/system/user-1000.slice.d/" not in out, out
    assert "MemoryAccounting=yes" not in out and "IOAccounting=yes" not in out, out

    # Idempotency note, verification pointers and rollback hint.
    assert "Idempotent" in out, out
    assert "-p DelegateControllers" in out, out
    assert "user.slice/user-1000.slice/user@1000.service/cgroup.controllers" in out, out
    assert "hermes-tests.slice/memory.max" in out, out
    assert "hermes-tests.slice/io.bfq.weight" in out, out
    assert "hermes-worker-*.scope/memory.max" in out, out
    assert "--revert" in out, out
    assert "--apply --with-memory-io" in out, out

    # D2 I12: the script (and its printed instructions for the gateway) never restart the gateway.
    assert "restart hermes-gateway" not in out, out

    # I9/U3 RabbitMQ block unchanged.
    assert "docker compose -f " in out and "--force-recreate --no-deps rabbitmq" in out, out
    assert "interval: 30s" in out and "timeout: 10s" in out, out
    assert "rabbitmq-diagnostics" in out and "start_period: 30s" in out, out
    assert not (tmp_path / "systemctl.log").exists()


def test_print_root_commands_output_is_valid_shell(tmp_path: Path) -> None:
    result = _run(tmp_path, "--print-root-commands")
    assert result.returncode == 0, result.stdout + result.stderr
    printed = tmp_path / "printed-root-commands.sh"
    printed.write_text(result.stdout, encoding="utf-8")
    check = subprocess.run(
        ["bash", "-n", str(printed)], capture_output=True, text=True, check=False
    )
    assert check.returncode == 0, check.stderr
