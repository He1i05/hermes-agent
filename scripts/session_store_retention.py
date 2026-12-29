#!/usr/bin/env python3
"""Bounded per-store session retention for Hermes ``state.db`` stores (Option C).

A per-store byte ceiling: a store is pruned only while its ``state.db`` exceeds
``max_store_mb`` (default 1,000 MB), oldest ended sessions first, never touching
pinned, open/active, archived or messaging sessions, and only for sessions that
ended at least ``min_age_days`` (14) ago.  Dry-run is the default; ``--apply``
deletes.  A manifest of every victim is written before the first mutation and a
structured JSON receipt is written for every run.

Policy comes from ``retention.sessions`` in the active Hermes config; the flags
below override it.  The tree is the REAL Hermes home (``--hermes-home``, default
``<real home>/.hermes``), not a profile's: inside a profile worker or a
profile-scoped cron tick ``HERMES_HOME`` points at ``profiles/<name>``, and a run
anchored there would only ever see that one store.

Safety rails:

* ``HERMES_RETENTION_SESSIONS_DISABLED=1`` in the environment skips every store
  (kill switch, checked before any store is opened).
* ``retention.sessions.enabled`` must be true for ``--apply``; ``--force``
  overrides it for a deliberate manual run.
* A live run against the root store requires a fresh, integrity-proven backup
  (``retention.sessions.root_backup_*``); no such backup means the root store is
  skipped with a recorded reason.  ``--root-backup-gate skip`` exists only for
  rehearsals on copies.
* Compaction is NOT this tool's job: DELETE only moves pages to the freelist;
  the sanctioned offline pre-start VACUUM (``touch
  ~/.hermes/state/vacuum-on-next-boot``) returns the space.

Usage (from the repo root, or via the deployed checkout):
    python3 scripts/session_store_retention.py                 # dry run, receipt + manifest
    python3 scripts/session_store_retention.py --apply         # live, needs enabled: true
    python3 scripts/session_store_retention.py --store builder --max-store-mb 200 --apply --force
    python3 scripts/session_store_retention.py --json           # machine-readable receipt on stdout

Scheduled entry (the daily ``hermes-disk-reaper`` maintenance job) runs::

    python3 scripts/session_store_retention.py --apply --if-enabled --summary

``--if-enabled`` makes ``retention.sessions.enabled`` the single live switch:
while it is false the scheduled run is a dry run and exits 0, so activating the
pruner is a config change, not a code change.  ``--summary`` prints one
greppable ``session-retention ...`` line (the structured logger gets the same
line) and the JSON receipt stays on disk.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hermes_cli.session_store_retention import (  # sys.path bootstrap above
    KILL_SWITCH_ENV,
    SessionStorePolicy,
    discover_stores,
    format_receipt,
    kill_switch_active,
    policy_from_config,
    receipt_summary_line,
    run_session_store_retention,
)


def _setup_logging(home: Path) -> None:
    """Best-effort structured logging so the receipt line lands in ``<home>/logs``.

    The module logs one greppable ``session-retention ...`` record per run; a
    cron ``no_agent`` script has no logging configured otherwise.  A logging
    failure must never abort a retention run.
    """
    try:
        from hermes_logging import setup_logging

        setup_logging(hermes_home=home)
    except Exception:  # health: allow BLE001 S110 -- logging setup is never fatal to a retention run
        pass


def _config_section() -> dict:
    try:
        from hermes_cli.config import load_config

        section = load_config().get("retention")
        return section if isinstance(section, dict) else {}
    except Exception:  # health: allow BLE001 -- a malformed or unreadable config must fall back to the conservative defaults, never abort a retention run
        return {}


def _sessions_section() -> dict:
    section = _config_section().get("sessions")
    return section if isinstance(section, dict) else {}


def hermes_home(explicit: Path | None) -> Path:
    """The Hermes home holding every profile, not one profile's home."""
    if explicit is not None:
        return explicit
    from hermes_constants import get_real_home

    return Path(get_real_home()) / ".hermes"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="delete (default is dry run)")
    mode.add_argument("--dry-run", dest="dry_run", action="store_true",
                      help="explicit form of the default: report only, delete nothing")
    parser.add_argument("--force", action="store_true",
                        help="with --apply: run even when retention.sessions.enabled is false")
    parser.add_argument("--if-enabled", dest="if_enabled", action="store_true",
                        help="with --apply: downgrade to a dry run (exit 0) when "
                             "retention.sessions.enabled is false instead of refusing; "
                             "the scheduled maintenance step uses this so the config "
                             "flag is the single live switch")
    parser.add_argument("--hermes-home", type=Path, default=None,
                        help="Hermes home to scan (default: <real home>/.hermes)")
    parser.add_argument("--store", action="append", default=None, metavar="NAME",
                        help="only this store (repeatable; 'default' is the root store)")
    parser.add_argument("--max-store-mb", type=int, default=None,
                        help="per-store ceiling in MB (default: 1000)")
    parser.add_argument("--min-age-days", type=float, default=None,
                        help="never delete a session that ended more recently (default: 14)")
    parser.add_argument("--headroom-mb", type=int, default=None,
                        help="extra MB to reclaim beyond the overshoot (default: 8)")
    parser.add_argument("--keep-sources", default=None,
                        help="comma-separated messaging sources never pruned "
                             "(default: discord,telegram,slack,whatsapp,signal)")
    parser.add_argument("--root-backup-gate", choices=("require", "skip"), default=None,
                        help="root-store backup precondition (default: config)")
    parser.add_argument("--verify-backup-integrity", action="store_true",
                        help="run the root backup's full PRAGMA integrity_check even in a "
                             "dry run (the G4a activation receipt; can take ~12 min)")
    parser.add_argument("--receipt", type=Path, default=None, help="receipt JSON path")
    parser.add_argument("--manifest", type=Path, default=None, help="victim manifest path")
    parser.add_argument("--json", action="store_true", help="print the receipt JSON on stdout")
    parser.add_argument("--summary", action="store_true",
                        help="print one greppable key=value line (cron/log use)")
    parser.add_argument("--quiet", action="store_true", help="only print when something happened")
    return parser.parse_args(argv)


def _policy(args: argparse.Namespace) -> SessionStorePolicy:
    policy = policy_from_config(_sessions_section())
    sources = None
    if args.keep_sources:
        sources = tuple(part.strip() for part in args.keep_sources.split(",") if part.strip())
    gate = policy.root_backup_require
    if args.root_backup_gate == "require":
        gate = True
    elif args.root_backup_gate == "skip":
        gate = False
    # ``replace`` keeps every field parsed from ``retention.sessions`` that has
    # no CLI flag (row caps, per-store overrides, per-store backup gate, backup
    # age/path/integrity knobs); only the flags below override the config.
    return replace(
        policy,
        max_store_bytes=(policy.max_store_bytes if args.max_store_mb is None
                         else max(1, args.max_store_mb) * 1024 * 1024),
        min_age_days=policy.min_age_days if args.min_age_days is None else max(0.0, args.min_age_days),
        headroom_bytes=(policy.headroom_bytes if args.headroom_mb is None
                        else max(0, args.headroom_mb) * 1024 * 1024),
        keep_sources=policy.keep_sources if sources is None else sources,
        root_backup_require=gate,
    )


def _exit_code(receipt: dict) -> int:
    if receipt.get("kill_switch"):
        return 3
    if any(store.get("status") == "error" for store in receipt.get("stores", [])):
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    home = hermes_home(args.hermes_home)
    if not home.is_dir():
        print(f"no Hermes home at {home}", file=sys.stderr)
        return 2
    if not discover_stores(home):
        print(f"no state.db stores under {home}", file=sys.stderr)
        return 2
    _setup_logging(home)
    dry_run = not args.apply
    enabled = str(_sessions_section().get("enabled", False)).strip().lower() in {
        "1", "true", "yes", "on"}
    if not dry_run and not args.force and not enabled:
        if args.if_enabled:
            # The scheduled entry requests apply and lets the durable config
            # flag decide: a disabled policy means dry-run, not a failure.
            dry_run = True
            print("retention.sessions.enabled is false: scheduled run downgraded to a dry run",
                  file=sys.stderr)
        else:
            print("refusing --apply: retention.sessions.enabled is false "
                  "(set it in config.yaml, or pass --force for a deliberate manual run)",
                  file=sys.stderr)
            return 3
    if kill_switch_active():
        print(f"{KILL_SWITCH_ENV} is set: every store will be skipped", file=sys.stderr)
    try:
        policy = _policy(args)
    except ValueError as exc:
        print(f"invalid retention configuration: {exc}", file=sys.stderr)
        return 2
    receipt = run_session_store_retention(
        home,
        policy=policy,
        dry_run=dry_run,
        store_names=args.store,
        receipt_path=args.receipt,
        manifest_path=args.manifest,
        verify_backup_integrity=args.verify_backup_integrity,
    )
    if args.json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    elif args.summary:
        print(receipt_summary_line(receipt))
    elif not args.quiet or receipt.get("fleet", {}).get("rows_deleted") or receipt.get("dry_run"):
        print(format_receipt(receipt))
    if not args.json:
        print(f"manifest: {receipt.get('manifest_path')}\nreceipt:  {receipt.get('receipt_path')}",
              file=sys.stderr)
    return _exit_code(receipt)


if __name__ == "__main__":
    sys.exit(main())
