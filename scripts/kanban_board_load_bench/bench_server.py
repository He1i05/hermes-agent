"""Load harness: serve GET /board from a chosen hermes source tree on a throwaway port.

Measures, in-process:
  * event-loop lag samples (a 10 ms tick that must not slip) — the "event loop stalled" signal;
  * the loop thread's own CPU seconds from /proc/self/task/<tid>/stat, plus process CPU;
  * how many times the route actually recomputed the board, when the source exposes it.

Usage: bench_server.py --source PATH --home PATH --port N --duration S --out FILE --ready FILE
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path

import bootstrap


def clock_ticks() -> int:
    return os.sysconf("SC_CLK_TCK")


def thread_cpu_seconds(tid: int) -> float:
    """utime+stime of one thread, in seconds (Linux /proc; *tid* is a native id)."""
    try:
        stat = Path(f"/proc/self/task/{tid}/stat").read_text(encoding="utf-8")
    except OSError:
        return 0.0
    fields = stat.rsplit(")", 1)[1].split()
    # After "comm)": state=0 … cmajflt=10, utime=11, stime=12 (proc(5), shifted by one).
    utime, stime = int(fields[11]), int(fields[12])
    return (utime + stime) / clock_ticks()


def process_cpu_seconds() -> float:
    t = os.times()
    return t.user + t.system


def load_plugin(source_root: Path):
    plugin_path = source_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("kanban_bench_plugin", plugin_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


async def lag_monitor(stop: asyncio.Event, samples: list[float], interval: float = 0.010) -> None:
    while not stop.is_set():
        t0 = time.perf_counter()
        await asyncio.sleep(interval)
        elapsed = time.perf_counter() - t0
        samples.append(max(0.0, elapsed - interval))


async def main(args) -> int:
    bootstrap.pin_scratch_kanban_home(args.home)
    source_root = bootstrap.pin_source(args.source)

    import uvicorn
    from fastapi import FastAPI

    plugin = load_plugin(source_root)
    app = FastAPI()
    app.include_router(plugin.router, prefix="/api/plugins/kanban")

    config = uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve())
    while not server.started:
        if server_task.done():
            raise RuntimeError("uvicorn failed to start")
        await asyncio.sleep(0.05)

    loop_tid = threading.get_native_id()
    await asyncio.to_thread(Path(args.ready).write_text, str(loop_tid), encoding="utf-8")
    # Measurement starts only when the driver says the instance is warm (it fetches /board
    # itself first when asked), so a cold first read never pollutes the steady-state numbers.
    go_path = Path(args.go)
    go_deadline = time.time() + 300
    while not await asyncio.to_thread(go_path.exists):
        if time.time() > go_deadline:
            raise RuntimeError("driver never signalled go")
        await asyncio.sleep(0.05)

    lag_samples: list[float] = []
    stop_monitor = asyncio.Event()
    monitor_task = asyncio.create_task(lag_monitor(stop_monitor, lag_samples))

    cpu0_thread, cpu0_proc, t0 = thread_cpu_seconds(loop_tid), process_cpu_seconds(), time.perf_counter()

    deadline = t0 + args.duration
    stop_file = Path(args.stop)
    while time.perf_counter() < deadline:
        if await asyncio.to_thread(stop_file.exists):
            break
        await asyncio.sleep(0.2)

    wall = time.perf_counter() - t0
    cpu_thread = thread_cpu_seconds(loop_tid) - cpu0_thread
    cpu_proc = process_cpu_seconds() - cpu0_proc
    stop_monitor.set()
    await monitor_task

    server.should_exit = True
    await server_task

    lag_ms = sorted(s * 1000.0 for s in lag_samples)
    results = {
        "source": str(source_root),
        "port": args.port,
        "wall_seconds": round(wall, 2),
        "loop_thread_cpu_seconds": round(cpu_thread, 2),
        "loop_thread_cpu_pct_one_core": round(100.0 * cpu_thread / wall, 1) if wall else None,
        "process_cpu_seconds": round(cpu_proc, 2),
        "process_cpu_pct_one_core": round(100.0 * cpu_proc / wall, 1) if wall else None,
        "lag_samples": len(lag_ms),
        "lag_max_ms": round(lag_ms[-1], 1) if lag_ms else None,
        "lag_p99_ms": round(lag_ms[int(len(lag_ms) * 0.99)] if lag_ms else 0.0, 1),
        "lag_p50_ms": round(lag_ms[len(lag_ms) // 2], 1) if lag_ms else None,
        "stalls_gt_100ms": sum(1 for v in lag_ms if v > 100.0),
        "stalls_gt_250ms": sum(1 for v in lag_ms if v > 250.0),
        "stalls_gt_1000ms": sum(1 for v in lag_ms if v > 1000.0),
        "board_recomputes": getattr(plugin, "_BOARD_COMPUTE_COUNT", None),
        "board_cache_hits": getattr(plugin, "_BOARD_HIT_COUNT", None),
        "board_reads": len(getattr(plugin, "_test_board_reads", []) or []) or None,
    }
    await asyncio.to_thread(Path(args.out).write_text, json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--home", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ready", required=True)
    parser.add_argument("--stop", required=True)
    parser.add_argument("--go", required=True)
    sys.exit(asyncio.run(main(parser.parse_args())))
