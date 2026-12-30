"""Read-only guardrail-stop measurement report for a Kanban board DB.

Answers the 24h measurement question before any worker cap is raised: how many guardrail
stops happened, by reason, what the run had consumed when it stopped, which profiles and
workspace kinds were hit, and how blocked/gave_up outcomes split by class.

The DB is opened through a ``mode=ro`` SQLite URI with ``PRAGMA query_only=ON``; schema
init/migrations never run here, so pointing it at a live board only reads. Run it as
``hermes kanban guardrail-report --db ~/.hermes/kanban.db --days 1`` or
``python -m hermes_cli.kanban_guardrail_report --db PATH --days 1 [--since ISO] [--until ISO]``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from agent.worker_guardrails import classify_guardrail_stop
from hermes_cli.kanban_failure_class import classify_run

DEFAULT_WINDOW_DAYS = 1.0
_CLASS_OUTCOMES = ("blocked", "gave_up")
_USAGE_METRICS = ("tokens", "api_calls", "tool_calls", "wall_seconds")

_RUNS_SQL = """
SELECT r.id, r.task_id, r.profile, r.outcome, r.metadata, r.error,
       r.started_at, r.ended_at,
       t.workspace_kind AS workspace_kind, t.assignee AS assignee
FROM task_runs r
LEFT JOIN tasks t ON t.id = r.task_id
WHERE r.ended_at IS NOT NULL AND r.ended_at >= ? AND r.ended_at <= ?
ORDER BY r.ended_at ASC, r.id ASC
"""


def _parse_iso(value: str, *, label: str) -> float:
    text = str(value).strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{label}: not an ISO-8601 date/time: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def resolve_window(
    *,
    days: float = DEFAULT_WINDOW_DAYS,
    since: Optional[str] = None,
    until: Optional[str] = None,
    now: Optional[float] = None,
) -> tuple[int, int]:
    """Epoch ``(since, until)`` for the report window; ``--since``/``--until`` override ``days``."""
    end = time.time() if now is None else float(now)
    if until:
        end = _parse_iso(until, label="--until")
    if since:
        start = _parse_iso(since, label="--since")
    else:
        if not days or days <= 0:
            raise ValueError("--days must be a positive number of days")
        start = end - float(days) * 86400.0
    if start > end:
        raise ValueError("--since must not be after --until")
    return int(start), int(end)


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    path = Path(db_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"kanban DB not found: {path}")
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def _metadata(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw:
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _number(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _usage_values(meta: Mapping[str, Any]) -> dict[str, float]:
    """Consumption snapshot a guardrail stop carried (``resume_state.usage``, else ``usage``)."""
    resume = meta.get("resume_state")
    state = resume if isinstance(resume, Mapping) else {}
    usage = state.get("usage")
    if not isinstance(usage, Mapping):
        usage = meta.get("usage")
    if not isinstance(usage, Mapping):
        return {}
    values: dict[str, float] = {}
    for metric in _USAGE_METRICS:
        entry = usage.get(metric)
        if isinstance(entry, Mapping):
            entry = entry.get("used")
        number = _number(entry)
        if number is not None:
            values[metric] = number
    return values


def _new_bucket() -> dict[str, Any]:
    return {"runs": 0, "guardrail_stops": 0, "by_reason": {}, "gave_up": 0, "blocked": 0}


def _merge_consumption(bucket: dict[str, Any], values: Mapping[str, float]) -> None:
    bucket["stops"] += 1
    if values:
        bucket["with_usage"] += 1
    for metric, value in values.items():
        stats = bucket["usage"].setdefault(metric, {"n": 0, "total": 0.0, "max": 0.0})
        stats["n"] += 1
        stats["total"] += value
        stats["max"] = max(stats["max"], value)


def _finalize_consumption(bucket: dict[str, Any]) -> dict[str, Any]:
    for stats in bucket["usage"].values():
        n = stats["n"]
        stats["mean"] = round(stats["total"] / n, 1) if n else 0.0
        stats["total"] = round(stats["total"], 1)
        stats["max"] = round(stats["max"], 1)
    return bucket


def _finalize_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    bucket["by_reason"] = dict(sorted(bucket["by_reason"].items()))
    return bucket


def build_guardrail_report(
    db_path: Path | str,
    *,
    days: float = DEFAULT_WINDOW_DAYS,
    since: Optional[str] = None,
    until: Optional[str] = None,
    now: Optional[float] = None,
) -> dict[str, Any]:
    """Aggregate guardrail stops and blocked/gave_up outcomes over the window (read-only)."""
    path = Path(db_path).expanduser()
    window_since, window_until = resolve_window(days=days, since=since, until=until, now=now)
    with contextlib.closing(_connect_readonly(path)) as conn:
        rows = conn.execute(_RUNS_SQL, (window_since, window_until)).fetchall()

    stops_total = 0
    by_reason: dict[str, int] = {}
    by_reason_outcome: dict[str, dict[str, int]] = {}
    consumption: dict[str, dict[str, Any]] = {}
    outcomes: dict[str, dict[str, int]] = {outcome: {} for outcome in _CLASS_OUTCOMES}
    outcomes_total: dict[str, int] = {outcome: 0 for outcome in _CLASS_OUTCOMES}
    by_profile: dict[str, dict[str, Any]] = {}
    by_kind: dict[str, dict[str, Any]] = {}

    for row in rows:
        outcome = str(row["outcome"] or "")
        meta = _metadata(row["metadata"])
        stop_reason = classify_guardrail_stop(outcome, meta)
        profile = str(row["profile"] or row["assignee"] or "").strip() or "unknown"
        kind = str(row["workspace_kind"] or "").strip() or "unknown"
        for bucket in (
            by_profile.setdefault(profile, _new_bucket()),
            by_kind.setdefault(kind, _new_bucket()),
        ):
            bucket["runs"] += 1
            if outcome in _CLASS_OUTCOMES:
                bucket[outcome] += 1
            if stop_reason:
                bucket["guardrail_stops"] += 1
                bucket["by_reason"][stop_reason] = bucket["by_reason"].get(stop_reason, 0) + 1
        if stop_reason:
            stops_total += 1
            by_reason[stop_reason] = by_reason.get(stop_reason, 0) + 1
            split = by_reason_outcome.setdefault(stop_reason, {})
            split[outcome] = split.get(outcome, 0) + 1
            bucket = consumption.setdefault(stop_reason, {"stops": 0, "with_usage": 0, "usage": {}})
            _merge_consumption(bucket, _usage_values(meta))
        if outcome in _CLASS_OUTCOMES:
            outcomes_total[outcome] += 1
            klass = "guardrail" if stop_reason else (classify_run(row) or "unknown")
            outcomes[outcome][klass] = outcomes[outcome].get(klass, 0) + 1

    return {
        "db": str(path),
        "generated_at": int(time.time() if now is None else now),
        "window": {
            "since": window_since,
            "until": window_until,
            "days": round((window_until - window_since) / 86400.0, 4),
        },
        "terminal_runs": len(rows),
        "guardrail_stops": {
            "total": stops_total,
            "by_reason": dict(sorted(by_reason.items())),
            "by_reason_outcome": {
                reason: dict(sorted(split.items()))
                for reason, split in sorted(by_reason_outcome.items())
            },
            "consumption_at_stop": {
                reason: _finalize_consumption(bucket)
                for reason, bucket in sorted(consumption.items())
            },
        },
        "outcomes_by_class": {
            outcome: {"total": outcomes_total[outcome], "by_class": dict(sorted(outcomes[outcome].items()))}
            for outcome in _CLASS_OUTCOMES
        },
        "by_profile": {name: _finalize_bucket(bucket) for name, bucket in sorted(by_profile.items())},
        "by_workspace_kind": {name: _finalize_bucket(bucket) for name, bucket in sorted(by_kind.items())},
    }


def _fmt_number(value: Any) -> str:
    number = float(value)
    if number.is_integer():
        return f"{int(number):,}"
    return f"{number:,.1f}"


def render_guardrail_report(report: Mapping[str, Any]) -> str:
    """Human-readable rendering of :func:`build_guardrail_report`'s dict."""
    window = report["window"]
    since = datetime.fromtimestamp(window["since"], tz=timezone.utc).isoformat()
    until = datetime.fromtimestamp(window["until"], tz=timezone.utc).isoformat()
    stops = report["guardrail_stops"]
    lines = [
        f"Guardrail-stop report — {report['db']}",
        f"Window (UTC): {since} .. {until} ({window['days']}d) | terminal runs: {report['terminal_runs']:,}",
        "",
        f"Guardrail stops: {stops['total']:,}",
    ]
    if not stops["total"]:
        lines.append("  (none in this window)")
    for reason, count in stops["by_reason"].items():
        split = stops["by_reason_outcome"].get(reason, {})
        outcome_text = ", ".join(f"{name}={value}" for name, value in split.items())
        lines.append(f"  {reason:<28} {count:>5}  ({outcome_text})")
    if stops["by_reason"]:
        lines.append("  consumption at stop (used):")
        for reason, bucket in stops["consumption_at_stop"].items():
            usage = bucket["usage"]
            parts = []
            for metric in _USAGE_METRICS:
                stats = usage.get(metric)
                if not stats or not stats.get("n"):
                    parts.append(f"{metric}=n/a")
                    continue
                parts.append(f"{metric} mean {_fmt_number(stats['mean'])} max {_fmt_number(stats['max'])}")
            lines.append(
                f"    {reason:<26} stops={bucket['stops']} usage_samples={bucket['with_usage']} | "
                + " | ".join(parts)
            )
    lines.append("")
    lines.append("Blocked / gave_up outcomes by class:")
    for outcome in _CLASS_OUTCOMES:
        entry = report["outcomes_by_class"][outcome]
        classes = ", ".join(f"{name}={count}" for name, count in entry["by_class"].items()) or "—"
        lines.append(f"  {outcome:<8} total {entry['total']} — {classes}")
    for label, key in (("profile", "by_profile"), ("workspace_kind", "by_workspace_kind")):
        lines.append("")
        lines.append(f"By {label}:")
        buckets = report[key]
        if not buckets:
            lines.append("  (no runs)")
        for name, bucket in buckets.items():
            reasons = ", ".join(f"{reason}={count}" for reason, count in bucket["by_reason"].items()) or "—"
            lines.append(
                f"  {name:<22} runs={bucket['runs']} guardrail_stops={bucket['guardrail_stops']} "
                f"({reasons}) gave_up={bucket['gave_up']} blocked={bucket['blocked']}"
            )
    return "\n".join(lines)


def _default_db_path() -> Path:
    from hermes_cli.kanban_db import kanban_db_path

    return kanban_db_path()


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hermes kanban guardrail-report",
        description="Read-only guardrail-stop measurement report for a Kanban board DB.",
    )
    parser.add_argument(
        "--db", default=None,
        help="Kanban SQLite DB path (default: the active board's DB). Opened read-only.",
    )
    parser.add_argument(
        "--days", type=float, default=DEFAULT_WINDOW_DAYS,
        help="Trailing window in days (default 1 = the 24h guardrail measurement).",
    )
    parser.add_argument(
        "--since", default=None,
        help="Window start as ISO-8601 (UTC when naive); overrides --days.",
    )
    parser.add_argument("--until", default=None, help="Window end as ISO-8601 (default: now).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit the report as JSON.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        db_path = Path(args.db).expanduser() if args.db else _default_db_path()
        report = build_guardrail_report(db_path, days=args.days, since=args.since, until=args.until)
    except (FileNotFoundError, ValueError) as exc:
        print(f"guardrail-report: {exc}", file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_guardrail_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
