#!/usr/bin/env python3
"""Bounded retention for per-profile caches and checkpoint stores.

Dry-run by default; ``--apply`` deletes (``--dry-run`` is the explicit spelling of
the default). Every planned removal is written to the manifest BEFORE anything is
deleted (``--manifest``, default ``retention-manifest.txt`` /
``retention-manifest.dryrun.txt`` next to the CWD).

Policy comes from the ``retention:`` section of the active Hermes config
(``~/.hermes/config.yaml``), with the flags below as explicit overrides.

All profiles are scanned, so the tree is the REAL Hermes home (``--hermes-home``,
default ``<real home>/.hermes``) and not a profile's: inside a profile worker,
gateway or profile-scoped cron tick ``HERMES_HOME`` points at
``profiles/<name>``, and a run anchored there finds no caches and reports
success forever (the trap ``scripts/hermes-disk-reaper.py`` names).

Usage (from the repo root, or via the deployed checkout):
    python3 scripts/profile_retention.py                    # dry run
    python3 scripts/profile_retention.py --apply --quiet    # what cron runs
    python3 scripts/profile_retention.py --apply --cache-max-profile-mb 1024

Hot paths are never scanned. ``profiles/<name>/cache/`` and
``profiles/<name>/checkpoints/`` are the profile roots; the home-level ``gc``
sweep adds ``installs/`` (live store + the newest N) and the unowned throwaway
trees (``~/tmp-review-*``, ``~/tmp-clones``, ``generation-pool``,
``work/recovery-fix``, registered-out ``hermes-agent/.worktrees``). A database
keeps its directory alive only while it is LIVE (canonical path, live inode, or
held open by a process); probe-HOME copies age out on their directory mtime.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hermes_cli.storage_retention import (  # sys.path bootstrap above
    CachePolicy,
    CheckpointPolicy,
    HomeGcPolicy,
    format_report,
    gc_policy_from_config,
    policies_from_config,
    run_retention,
)


def _config_section() -> dict:
    try:
        from hermes_cli.config import load_config

        section = load_config().get("retention")
        return section if isinstance(section, dict) else {}
    except Exception:  # health: allow BLE001 -- a malformed or unreadable config must fall back to the conservative defaults, never abort a retention run
        return {}


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="delete (default is dry run)")
    mode.add_argument("--dry-run", dest="dry_run", action="store_true",
                      help="explicit form of the default: report only, delete nothing")
    parser.add_argument("--manifest", type=Path, default=None, help="manifest output path")
    parser.add_argument("--hermes-home", type=Path, default=None,
                        help="Hermes home to scan (default: <real home>/.hermes)")
    parser.add_argument("--profiles-root", type=Path, default=None,
                        help="profiles directory (default: <hermes home>/profiles)")
    parser.add_argument("--kanban-db", type=Path, default=None,
                        help="kanban database used to protect scratch owned by open cards")
    parser.add_argument("--quiet", action="store_true", help="only print when something was removed")
    parser.add_argument("--cache-max-age-days", type=float, default=None)
    parser.add_argument("--cache-scratch-max-age-days", type=float, default=None)
    parser.add_argument("--cache-min-age-hours", type=float, default=None)
    parser.add_argument("--cache-max-profile-mb", type=int, default=None)
    parser.add_argument("--cache-scratch-cap-mb", type=int, default=None,
                        help="per-profile cache/scratch byte cap in MB (0 disables)")
    parser.add_argument("--cache-clock", choices=("content", "dir"), default=None,
                        help="scratch eviction clock: content (newest file write) or dir (legacy)")
    parser.add_argument("--cache-walk-budget-seconds", type=float, default=None,
                        help="wall-clock budget for the content-age walk of one sweep")
    parser.add_argument("--checkpoint-keep-last", type=int, default=None)
    parser.add_argument("--checkpoint-max-age-days", type=float, default=None)
    parser.add_argument("--checkpoint-min-keep-hours", type=float, default=None)
    parser.add_argument("--checkpoint-max-profile-mb", type=int, default=None)
    parser.add_argument("--gc-keep-installs", type=int, default=None,
                        help="install stores to keep besides the live one (default: 2)")
    parser.add_argument("--gc-throwaway-max-age-days", type=float, default=None,
                        help="unowned throwaway trees older than this are removed (default: 3)")
    parser.add_argument("--no-home-gc", action="store_true",
                        help="only sweep profile caches/checkpoints (skip installs and throwaways)")
    return parser.parse_args(argv)


def hermes_home(explicit: Path | None) -> Path:
    """The Hermes home holding every profile, not one profile's home.

    ``get_hermes_home()`` honours ``HERMES_HOME``, which a profile worker, a
    profile-scoped gateway and a profile-scoped cron tick all set to
    ``profiles/<name>``. Anchoring there makes ``<home>/profiles`` and
    ``<home>/kanban.db`` miss the real tree, so the run finds nothing to do and
    reports success forever while the ceilings stay unenforced.
    """
    if explicit is not None:
        return explicit
    from hermes_constants import get_real_home

    return Path(get_real_home()) / ".hermes"


def policies(args: argparse.Namespace) -> tuple[CachePolicy, CheckpointPolicy]:
    cache_policy, checkpoint_policy = policies_from_config(_config_section())
    cache_policy = CachePolicy(
        max_age_days=cache_policy.max_age_days if args.cache_max_age_days is None else args.cache_max_age_days,
        min_age_hours=cache_policy.min_age_hours if args.cache_min_age_hours is None else args.cache_min_age_hours,
        max_bytes=cache_policy.max_bytes if args.cache_max_profile_mb is None else args.cache_max_profile_mb * 1024 * 1024,
        scratch_max_age_days=(
            cache_policy.scratch_max_age_days
            if args.cache_scratch_max_age_days is None
            else args.cache_scratch_max_age_days
        ),
        # Every field must be copied here: a knob omitted from this rebuild is
        # silently discarded before run_retention ever sees it.
        clock=cache_policy.clock if args.cache_clock is None else args.cache_clock,
        scratch_cap_bytes=(
            cache_policy.scratch_cap_bytes
            if args.cache_scratch_cap_mb is None
            else args.cache_scratch_cap_mb * 1024 * 1024
        ),
        content_walk_max_depth=cache_policy.content_walk_max_depth,
        content_walk_max_nodes=cache_policy.content_walk_max_nodes,
        content_walk_budget_seconds=(
            cache_policy.content_walk_budget_seconds
            if args.cache_walk_budget_seconds is None
            else args.cache_walk_budget_seconds
        ),
    )
    checkpoint_policy = CheckpointPolicy(
        keep_last_projects=(
            checkpoint_policy.keep_last_projects
            if args.checkpoint_keep_last is None else args.checkpoint_keep_last
        ),
        max_age_days=checkpoint_policy.max_age_days if args.checkpoint_max_age_days is None else args.checkpoint_max_age_days,
        min_keep_hours=checkpoint_policy.min_keep_hours if args.checkpoint_min_keep_hours is None else args.checkpoint_min_keep_hours,
        max_bytes=(
            checkpoint_policy.max_bytes
            if args.checkpoint_max_profile_mb is None
            else args.checkpoint_max_profile_mb * 1024 * 1024
        ),
    )
    return cache_policy, checkpoint_policy


def home_gc_policy(args: argparse.Namespace) -> HomeGcPolicy | None:
    """Home-level sweep policy: ``retention.gc`` overridden by the flags, None when disabled."""
    if args.no_home_gc:
        return None
    policy = gc_policy_from_config(_config_section())
    return HomeGcPolicy(
        keep_installs=policy.keep_installs if args.gc_keep_installs is None else args.gc_keep_installs,
        installs_min_age_hours=policy.installs_min_age_hours,
        throwaway_min_age_days=(
            policy.throwaway_min_age_days
            if args.gc_throwaway_max_age_days is None
            else args.gc_throwaway_max_age_days
        ),
        throwaway_min_age_hours=policy.throwaway_min_age_hours,
        sweep_installs=policy.sweep_installs,
        sweep_throwaways=policy.sweep_throwaways,
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    home = hermes_home(args.hermes_home)
    profiles_root = args.profiles_root or home / "profiles"
    kanban_db = args.kanban_db or home / "kanban.db"
    manifest = args.manifest or Path.cwd() / (
        "retention-manifest.txt" if args.apply else "retention-manifest.dryrun.txt"
    )
    cache_policy, checkpoint_policy = policies(args)
    if not profiles_root.is_dir():
        print(f"no profiles directory at {profiles_root}", file=sys.stderr)
        return 2
    report = run_retention(
        profiles_root,
        cache_policy=cache_policy,
        checkpoint_policy=checkpoint_policy,
        dry_run=not args.apply,
        manifest_path=manifest,
        kanban_db=kanban_db if kanban_db.is_file() else None,
        hermes_home=home,
        home_policy=home_gc_policy(args),
        repo_root=home / "hermes-agent",
    )
    if not args.quiet or report.cache_removed or report.checkpoint_removed or report.home_removed:
        print(format_report(report))
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
