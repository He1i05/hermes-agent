"""Default ``curator`` section of config.yaml: skill-curator schedule, pruning and backup policy."""

from __future__ import annotations

from typing import Any

# Curator — background maintenance of AGENT-CREATED skills (never hub-installed): marks
# long-unused skills stale, archives (never deletes) obsolete ones, optionally consolidates
# overlaps via a forked aux-model agent. Inactivity-triggered from session start, no cron
# daemon. `hermes curator status` shows the last run.
CURATOR_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "interval_hours": 24 * 7,  # hours between runs
    "min_idle_hours": 2,  # only run after the agent has been idle this long
    "stale_after_days": 14,  # mark "stale" after this many unused days
    "archive_after_days": 30,  # move to skills/.archive/ (recoverable) after this many
    # LLM consolidation (umbrella-building) pass. OFF = deterministic inactivity prune only, no
    # aux-model cost. `hermes curator run --consolidate` overrides once.
    "consolidate": False,
    # Also prune bundled built-ins (a suppression list stops `hermes update` restoring them);
    # hub-installed skills are NEVER pruned. OFF by default: shipped skills vanishing from
    # `skills_list` because nobody loaded them for 30 days surprised people (57 gone in one
    # startup tick). true = built-ins age out like agent-created skills.
    "prune_builtins": False,
    # TTL purge of skills/.archive/: 0 = never; > 0 lets the explicit `hermes curator purge`
    # delete older archived skills (never automatic; logged in the ledger).
    "archive_ttl_days": 0,
    # Before a consolidation pass (the only one that rewrites skill content in place), snapshot
    # ~/.hermes/skills/ to ~/.hermes/skills/.curator_backups/<utc-iso>/skills.tar.gz (`hermes curator
    # rollback`). The prune-only pass just moves directories into .archive/ and takes none.
    "backup": {
        "enabled": True,
        "keep": 2,  # retain last N regular snapshots
    },
},
