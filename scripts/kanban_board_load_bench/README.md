# Kanban `/board` load bench

A throwaway-port load test for `GET /api/plugins/kanban/board`: it measures the dashboard
event loop under concurrent board readers without touching the systemd `hermes-dashboard`
service or the live `kanban.db`.

```bash
# 1. A scratch HERMES_HOME holding a COPY of the board — never the live file.
#    Hermes exports TMPDIR=HERMES_HOME/cache/scratch; the ${TMPDIR:-/tmp} fallback is for bare shells.
BENCH_DIR="${TMPDIR:-/tmp}/kanban-board-bench"
mkdir -p "$BENCH_DIR/home"
sqlite3 "$HOME/.hermes/kanban.db" "VACUUM INTO '$BENCH_DIR/home/kanban.db'"   # consistent snapshot
# no sqlite3 CLI? cp the DB *and* its -wal sidecar so the copy is readable:
#   cp "$HOME/.hermes/kanban.db"* "$BENCH_DIR/home/"

# 2. 8 concurrent readers, 4 rounds each, against a copy of the tree under test:
scripts/kanban_board_load_bench/bench_drive.py \
  --label post --source "$PWD" --home "$BENCH_DIR/home" \
  --port 9127 --readers 8 --rounds 4 --duration 180 \
  --conditional --outdir "$BENCH_DIR/out"
```

`--source` picks the tree whose `hermes_cli` is imported (a meta-path editable install is
removed from `sys.meta_path` first, so a worktree really is the code under test).
`--conditional` replays the previous `ETag` as `If-None-Match` so the 304 path is exercised.
`--warm` fetches `/board` once before the readers start, so the measurement window holds only
steady-state cache hits (the server starts its clock when the driver signals `go`).
`--reader-interval S` spaces each reader's requests to model a tab's reload cadence instead of
hammering the endpoint back to back.

`summary.json` carries per-run:

* `server.loop_thread_cpu_pct_one_core` — CPU of the thread running the asyncio loop, from
  `/proc/self/task/<tid>/stat` (the number that pinned at 85–98 % before the board cache);
* `server.stalls_gt_250ms` / `lag_max_ms` — event-loop lag sampled every 10 ms;
* `server.board_recomputes` — real board reads the route performed (cache misses), when the
  tree under test exposes `_BOARD_COMPUTE_COUNT`;
* `requests_ok`, `latency_s`, `cache_headers` — what the simulated readers saw.
