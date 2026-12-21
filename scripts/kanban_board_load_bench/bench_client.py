"""One simulated reader: sequential GETs against a /board instance, reporting latencies.

Each round either fetches unconditionally or (``--conditional``) replays the last ETag in
``If-None-Match`` so the server can answer 304. Uses one keep-alive connection, like a tab.
"""
from __future__ import annotations

import argparse
import http.client
import json
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--out", required=True)
    parser.add_argument("--conditional", action="store_true")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="keep reading until this many seconds elapse (overrides --rounds)")
    parser.add_argument("--interval", type=float, default=0.0,
                        help="sleep this long between reads (models a tab's event-driven cadence)")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=args.timeout)
    results = []
    etag = None
    deadline = time.time() + args.seconds if args.seconds else None
    i = -1
    while True:
        i += 1
        if deadline is not None:
            if time.time() >= deadline:
                break
        elif i >= args.rounds:
            break
        headers = {"Connection": "keep-alive"}
        if args.conditional and etag:
            headers["If-None-Match"] = etag
        t0 = time.perf_counter()
        try:
            conn.request("GET", "/api/plugins/kanban/board", headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            dt = time.perf_counter() - t0
            if resp.status == 200:
                etag = resp.getheader("ETag") or etag
            results.append({
                "round": i,
                "status": resp.status,
                "seconds": round(dt, 4),
                "bytes": len(body),
                "cache": resp.getheader("X-Board-Cache"),
                "etag": resp.getheader("ETag"),
            })
        except (OSError, http.client.HTTPException, ValueError) as exc:
            results.append({"round": i, "status": None, "error": f"{type(exc).__name__}: {exc}"})
            break
        if args.interval:
            time.sleep(args.interval)
    conn.close()
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
