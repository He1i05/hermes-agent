#!/usr/bin/env bash
# Pi host governance: install/rollback the D2 systemd user units (design t_ae40f826).
#
#   --apply                install the cpu+pids units (Option A; no root, no gateway restart)
#   --apply --with-memory-io
#                          also install the deferred-root memory/io drop-ins; refuses until
#                          the user manager is delegated the memory and io controllers
#                          (I7/U1 root delegation, printed by --print-root-commands)
#   --revert               systemctl --user revert hermes-gateway.service, remove the slices
#                          and their drop-ins, daemon-reload (idempotent)
#   --status               print installed files, unit values, cgroup cpu.max and guard inputs
#   --print-root-commands  print the operator-only root delegation (I7/U1) and RabbitMQ
#                          healthcheck (I9/U3) commands; runs nothing
#
# Neither --apply nor --revert restarts hermes-gateway.service (D2 I12): the gateway drop-in
# takes effect on the next `systemctl --user restart hermes-gateway`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEMPLATE_DIR="$SCRIPT_DIR/pi_governance_units"
USER_UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
USER_ID="$(id -u)"
CONTROLLERS_FILE="${PI_GOVERNANCE_CONTROLLERS_FILE:-/sys/fs/cgroup/user.slice/user-${USER_ID}.slice/user@${USER_ID}.service/cgroup.controllers}"
FIRECRAWL_COMPOSE_FILE="${FIRECRAWL_COMPOSE_FILE:-$HOME/firecrawl/docker-compose.yaml}"

BASE_UNITS=(
  hermes-workers.slice
  hermes-tests.slice
  hermes-gateway.service.d/10-pi-governance.conf
)
DEFERRED_UNITS=(
  hermes-workers.slice.d/20-memory-io.conf
  hermes-tests.slice.d/20-memory-io.conf
  hermes-gateway.service.d/20-pi-governance-memory-io.conf
)

usage() {
  sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

_install_file() {
  local src="$1" dest="$2"
  install -D -m 0644 "$src" "$dest"
}

_controllers() {
  if [ -r "$CONTROLLERS_FILE" ]; then
    tr ' ' '\n' < "$CONTROLLERS_FILE" | sed '/^$/d'
  fi
}

_missing_controllers() {
  local controllers="$1" missing=""
  case " $controllers " in *" memory "*) ;; *) missing="memory" ;; esac
  case " $controllers " in *" io "*) ;; *) missing="${missing:+$missing }io" ;; esac
  printf '%s' "$missing"
}

_install_base() {
  local rel
  for rel in "${BASE_UNITS[@]}"; do
    _install_file "$TEMPLATE_DIR/$rel" "$USER_UNIT_DIR/$rel"
    echo "installed: $USER_UNIT_DIR/$rel"
  done
}

_install_deferred() {
  local controllers missing rel
  controllers="$(_controllers | tr '\n' ' ')"
  missing="$(_missing_controllers "$controllers")"
  if [ -n "$missing" ]; then
    echo "error: --with-memory-io refused: user manager controllers are [${controllers% }]; missing: ${missing}" >&2
    echo "       apply the I7/U1 root delegation first: $0 --print-root-commands" >&2
    return 1
  fi
  for rel in "${DEFERRED_UNITS[@]}"; do
    _install_file "$TEMPLATE_DIR/deferred-root/$rel" "$USER_UNIT_DIR/$rel"
    echo "installed (deferred-root): $USER_UNIT_DIR/$rel"
  done
}

_check_no_disk_swap() {
  if ! command -v swapon >/dev/null 2>&1; then
    echo "post-check: swapon not available; I6 no-swap-on-disk check skipped" >&2
    return 0
  fi
  local devices
  devices="$({ swapon --show --noheadings 2>/dev/null || true; } | awk '{print $1}')"
  if [ "$devices" = "/dev/zram0" ]; then
    echo "post-check: swap device(s) = /dev/zram0 only (I6 ok)"
    return 0
  fi
  echo "error: I6 no-swap-on-disk violated: swapon devices = [${devices//$'\n'/ }] (expected exactly /dev/zram0)" >&2
  return 1
}

_reload() {
  systemctl --user daemon-reload
}

_status() {
  echo "── installed pi-governance unit files ──"
  local rel found=0
  for rel in "${BASE_UNITS[@]}" "${DEFERRED_UNITS[@]}"; do
    if [ -f "$USER_UNIT_DIR/$rel" ]; then
      echo "  $USER_UNIT_DIR/$rel"
      found=1
    fi
  done
  [ "$found" = "1" ] || echo "  (none)"
  echo "── hermes-gateway.service (unit values; cpu/pids apply on daemon-reload, memory/io after U1) ──"
  systemctl --user show hermes-gateway.service \
    -p DropInPaths -p CPUWeight -p CPUQuotaPerSecUSec -p TasksMax -p Nice \
    -p MemoryHigh -p MemoryMax -p IOWeight 2>/dev/null || true
  echo "── gateway cgroup ──"
  local main_pid rel control
  main_pid="$(systemctl --user show -p MainPID --value hermes-gateway.service 2>/dev/null || true)"
  if [ -n "$main_pid" ] && [ "$main_pid" != "0" ] && [ -r "/proc/$main_pid/cgroup" ]; then
    rel="$(awk -F: '$1=="0" {print $3; exit}' "/proc/$main_pid/cgroup")"
    if [ -n "$rel" ]; then
      echo "  path: $rel"
      for control in cpu.max cpu.weight memory.max pids.max io.weight; do
        if [ -r "/sys/fs/cgroup${rel}/${control}" ]; then
          echo "  ${control}: $(cat "/sys/fs/cgroup${rel}/${control}")"
        fi
      done
    fi
  fi
  echo "── host guard inputs ──"
  echo "  controllers: $(_controllers | tr '\n' ' ')"
  awk '/^(MemTotal|MemAvailable|SwapTotal|SwapFree):/ {printf "  %s %s %s\n", $1, $2, $3}' /proc/meminfo 2>/dev/null || true
  if command -v df >/dev/null 2>&1; then
    df -h /dev/shm 2>/dev/null | sed 's/^/  /' || true
  fi
  _check_no_disk_swap || true
}

_apply() {
  local with_memory_io="$1"
  _install_base
  if [ "$with_memory_io" = "1" ]; then
    _install_deferred
  fi
  _reload
  _check_no_disk_swap
  echo "staged: hermes-gateway drop-ins apply on the next restart (this script never restarts hermes-gateway)"
  _status
}

_revert() {
  if systemctl --user revert hermes-gateway.service >/dev/null 2>&1; then
    echo "reverted: hermes-gateway.service drop-ins removed (systemctl --user revert)"
  else
    echo "note: systemctl --user revert hermes-gateway.service had nothing to revert or failed; removing our files"
  fi
  local rel
  for rel in "${BASE_UNITS[@]}" "${DEFERRED_UNITS[@]}"; do
    rm -f "$USER_UNIT_DIR/$rel"
  done
  rmdir --ignore-fail-on-non-empty \
    "$USER_UNIT_DIR/hermes-workers.slice.d" \
    "$USER_UNIT_DIR/hermes-tests.slice.d" \
    "$USER_UNIT_DIR/hermes-gateway.service.d" 2>/dev/null || true
  _reload
  echo "reverted: hermes-workers.slice and hermes-tests.slice removed; user manager reloaded"
  _status || true
}

_print_root_commands() {
  # Printed from the juozas shell; if someone prints it under sudo, aim the printed paths at the
  # invoking user instead of root (USER_ID would be 0).
  local uid="$USER_ID"
  if [ "$USER_ID" = "0" ] && [ -n "${SUDO_USER:-}" ]; then
    uid="$(id -u "$SUDO_USER" 2>/dev/null || echo "$USER_ID")"
  fi
  local user_cg="/sys/fs/cgroup/user.slice/user-${uid}.slice/user@${uid}.service"
  cat <<EOF
# ── I7/U1: root delegation for the memory + io controllers (USER-GO) ──
# Idempotent: the cmdline token is appended only when absent and the drop-in is written with the
# same bytes on every run; re-running after the reboot changes nothing.
# Applying this reboots (or restarts user@${uid}.service), which kills every live user scope: pick
# a maintenance window with no running kanban worker. Until then the deferred-root memory/io
# drop-ins stay uninstalled and hermes-gateway has no MemoryHigh/MemoryMax/IOWeight.
#
# 1) boot step first. Why: the Pi4 DTB /chosen/bootargs carries cgroup_disable=memory, so the
#    kernel boots with the memory cgroup controller off — a Delegate=...memory... drop-in alone
#    cannot expose memory.*. cmdline.txt is applied AFTER the DT bootargs, so appending
#    cgroup_enable=memory re-enables the controller; a reboot is mandatory for this one.
sudo install -d -m 0755 /root/u1-gate-backup
sudo sh -c '[ -e /root/u1-gate-backup/boot_firmware_cmdline.txt.orig ] || cp -a /boot/firmware/cmdline.txt /root/u1-gate-backup/boot_firmware_cmdline.txt.orig'
grep -qw cgroup_enable=memory /boot/firmware/cmdline.txt || printf ' cgroup_enable=memory' | sudo tee -a /boot/firmware/cmdline.txt >/dev/null
#
# 2) instance drop-in: delegate cpu cpuset io memory pids to user@${uid}.service.
#    No user-${uid}.slice.d accounting drop-in is needed: systemd enables the controllers a unit
#    needs for it and its parents, and the delegated user manager does the same for its own units
#    (man systemd.resource-control, "Enabling and disabling controllers"). Any older template-wide
#    /etc/systemd/system/user@.service.d/20-hermes-io.conf is superseded by this instance drop-in.
sudo install -d -m 0755 /etc/systemd/system/user@${uid}.service.d
sudo tee /etc/systemd/system/user@${uid}.service.d/90-hermes-delegate.conf >/dev/null <<'UNIT'
[Service]
Delegate=cpu cpuset io memory pids
UNIT
sudo systemctl daemon-reload
#
# 3) reboot to pass both gates (memory controller + delegation take effect at boot). A no-reboot
#    path for step 2 only exists after the cmdline reboot has happened and the Pi4 is idle:
#      sudo systemctl restart user@${uid}.service   # kills systemd --user, gateway, worker scopes
sudo systemctl reboot
#
# 4) after the reboot: install the deferred memory/io values from D2 (refuses until memory + io
#    are delegated; this script never restarts hermes-gateway.service itself, D2 I12):
bash ${SCRIPT_DIR}/pi_governance_units.sh --apply --with-memory-io
#
# verify the delegation, then the bound values:
#   systemctl show user@${uid} -p Delegate -p DelegateControllers -p DropInPaths --no-pager
#     -> Delegate=yes; DelegateControllers=cpu cpuset io memory pids;
#        DropInPaths contains /etc/systemd/system/user@${uid}.service.d/90-hermes-delegate.conf
#   cat ${user_cg}/cgroup.controllers
#     -> cpu cpuset io memory pids     (root: cat /sys/fs/cgroup/cgroup.controllers -> cpuset cpu io memory pids)
#   cat ${user_cg}/hermes.slice/hermes-tests.slice/memory.max      -> 2147483648
#   cat ${user_cg}/hermes.slice/hermes-tests.slice/io.bfq.weight   -> default 25  (io.weight is absent here)
#   cat ${user_cg}/hermes.slice/hermes-workers.slice/hermes-worker-*.scope/memory.max
#     -> finite (2147483648 once hermes-gateway runs with its drop-in; the slice cap is 4294967296)
#
# rollback (not for the same window as the apply above):
#   sudo rm /etc/systemd/system/user@${uid}.service.d/90-hermes-delegate.conf
#   sudo cp -a /root/u1-gate-backup/boot_firmware_cmdline.txt.orig /boot/firmware/cmdline.txt
#   sudo systemctl daemon-reload && sudo systemctl reboot
#   then: bash ${SCRIPT_DIR}/pi_governance_units.sh --revert   (removes the D2 user slices + drop-ins)

# ── I9/U3: RabbitMQ healthcheck 5s -> 30s (USER-GO; recreates firecrawl-rabbitmq-1) ──
# 1. In ${FIRECRAWL_COMPOSE_FILE}, service rabbitmq.healthcheck becomes:
#      test: ["CMD", "rabbitmq-diagnostics", "-q", "check_running"]
#      interval: 30s
#      timeout: 10s
#      retries: 3
#      start_period: 30s
# 2. recreate the container (restarts only the rabbitmq service of the firecrawl stack):
docker compose -f ${FIRECRAWL_COMPOSE_FILE} up -d --force-recreate --no-deps rabbitmq
# 3. verify (expect Interval 30000000000 = 30s, Timeout 10000000000 = 10s, StartPeriod 30000000000):
docker inspect firecrawl-rabbitmq-1 --format '{{json .Config.Healthcheck}}'
EOF
}

action=""
with_memory_io=0
while [ $# -gt 0 ]; do
  case "$1" in
    --apply) action="apply" ;;
    --revert) action="revert" ;;
    --status) action="status" ;;
    --with-memory-io) with_memory_io=1 ;;
    --print-root-commands) action="print-root-commands" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

case "$action" in
  apply) _apply "$with_memory_io" ;;
  revert) _revert ;;
  status) _status ;;
  print-root-commands) _print_root_commands ;;
  "")
    if [ "$with_memory_io" = "1" ]; then
      echo "error: --with-memory-io requires --apply" >&2
    fi
    usage >&2
    exit 2
    ;;
esac
