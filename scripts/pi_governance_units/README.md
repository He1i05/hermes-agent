# Pi host governance unit templates (D2, design t_ae40f826)

Installed by `scripts/pi_governance_units.sh --apply` into `${XDG_CONFIG_HOME:-~/.config}/systemd/user/`:

| Template | Unit | Exact D2 values | Binds |
|---|---|---|---|
| `hermes-gateway.service.d/10-pi-governance.conf` | `hermes-gateway.service` drop-in | `CPUWeight=800`, `CPUQuota=200%`, `TasksMax=512`, `Nice=0` | next gateway restart |
| `hermes-workers.slice` | `hermes-workers.slice` | `CPUWeight=50`, `CPUQuota=250%`, `TasksMax=2048` | now (cpu + pids delegated) |
| `hermes-tests.slice` | `hermes-tests.slice` | `CPUWeight=25`, `CPUQuota=150%`, `TasksMax=1024` | now (cpu + pids delegated) |
| `deferred-root/hermes-gateway.service.d/20-pi-governance-memory-io.conf` | gateway drop-in | `MemoryHigh=1200M`, `MemoryMax=2048M`, `IOWeight=300` | after root delegation (I7/U1) |
| `deferred-root/hermes-workers.slice.d/20-memory-io.conf` | workers slice drop-in | `MemoryHigh=3072M`, `MemoryMax=4096M`, `IOWeight=50` | after root delegation (I7/U1) |
| `deferred-root/hermes-tests.slice.d/20-memory-io.conf` | tests slice drop-in | `MemoryHigh=1024M`, `MemoryMax=2048M`, `IOWeight=25` | after root delegation (I7/U1) |

`--apply --with-memory-io` installs the deferred-root files and refuses until the user manager's
`cgroup.controllers` lists both `memory` and `io`. `--revert` runs
`systemctl --user revert hermes-gateway.service`, removes the slices and their drop-ins, and
reloads the user manager. Neither action restarts `hermes-gateway.service` (I12).

`--print-root-commands` prints the operator-only root delegation (I7/U1) and the RabbitMQ
healthcheck (I9/U3) commands: both need root or a firecrawl stack restart and are never run by a
worker.
