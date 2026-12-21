"""Drive the /board load test: one server instance + N concurrent simulated readers.

  bench_drive.py --label post --source <tree> --home <scratch-home> --port 9127 \
                 --readers 8 --rounds 4 --duration 180 --conditional

Writes ``<outdir>/server.json`` + ``<outdir>/reader-<i>.json`` and prints a summary.
Never touches the systemd dashboard: its own uvicorn instance, throwaway port, DB copy.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
PY = sys.executable


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--home", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--readers", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--duration", type=float, default=180.0)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--conditional", action="store_true")
    parser.add_argument("--reader-seconds", type=float, default=0.0,
                        help="readers loop for this long instead of a fixed round count")
    parser.add_argument("--warm", action="store_true",
                        help="fetch /board once before the readers start (measures steady-state hits)")
    parser.add_argument("--reader-interval", type=float, default=0.0,
                        help="sleep between a reader's requests (models a tab's reload cadence)")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ready = outdir / "ready"
    stop = outdir / "stop"
    go = outdir / "go"
    for p in (ready, stop, go):
        if p.exists():
            p.unlink()

    server = subprocess.Popen(
        [PY, str(BENCH / "bench_server.py"), "--source", args.source, "--home", args.home,
         "--port", str(args.port), "--duration", str(args.duration),
         "--out", str(outdir / "server.json"), "--ready", str(ready), "--stop", str(stop),
         "--go", str(go)],
        cwd=str(BENCH), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    deadline = time.time() + 90
    while time.time() < deadline:
        if ready.exists():
            break
        if server.poll() is not None:
            print(server.stdout.read() if server.stdout else "", file=sys.stderr)
            return 1
        time.sleep(0.1)
    else:
        server.kill()
        return 1
    print(f"[{args.label}] server ready on port {args.port}")

    if args.warm:
        import http.client

        t0 = time.time()
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=300)
        conn.request("GET", "/api/plugins/kanban/board")
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        print(f"[{args.label}] warm fetch: status={resp.status} bytes={len(body)} "
              f"seconds={time.time() - t0:.1f}")

    go.write_text("1", encoding="utf-8")   # server starts its measurement window here

    clients = []
    for i in range(args.readers):
        cmd = [PY, str(BENCH / "bench_client.py"), "--port", str(args.port),
               "--rounds", str(args.rounds), "--out", str(outdir / f"reader-{i}.json")]
        if args.conditional:
            cmd.append("--conditional")
        if args.reader_seconds:
            cmd.extend(["--seconds", str(args.reader_seconds)])
        if args.reader_interval:
            cmd.extend(["--interval", str(args.reader_interval)])
        clients.append(subprocess.Popen(cmd, cwd=str(BENCH), stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True))

    for c in clients:
        try:
            c.wait(timeout=args.duration + 120)
        except subprocess.TimeoutExpired:
            c.kill()
    stop.write_text("1", encoding="utf-8")
    try:
        out, _ = server.communicate(timeout=args.duration + 120)
    except subprocess.TimeoutExpired:
        server.kill()
        try:
            out, _ = server.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            out = ""

    server_results = json.loads((outdir / "server.json").read_text(encoding="utf-8-sig"))
    readers = [json.loads((outdir / f"reader-{i}.json").read_text(encoding="utf-8-sig"))
               for i in range(args.readers) if (outdir / f"reader-{i}.json").exists()]

    flat = [r for reader in readers for r in reader if r.get("status") == 200]
    latencies = sorted(r["seconds"] for r in flat)
    summary = {
        "label": args.label,
        "readers": args.readers,
        "rounds_per_reader": args.rounds,
        "requests_ok": len(flat),
        "statuses": {str(s): sum(1 for reader in readers for r in reader if r.get("status") == s)
                     for s in {r.get("status") for reader in readers for r in reader}},
        "latency_s": {
            "min": latencies[0] if latencies else None,
            "p50": latencies[len(latencies) // 2] if latencies else None,
            "max": latencies[-1] if latencies else None,
        },
        "cache_headers": {h: sum(1 for r in flat if r.get("cache") == h)
                          for h in {r.get("cache") for r in flat}},
        "body_bytes": sorted({r["bytes"] for r in flat}),
        "server": server_results,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if server.returncode not in (0, None):
        print(out or "", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
