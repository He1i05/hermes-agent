"""Default ``retention`` section of config.yaml: bounded cache, checkpoint and session-store retention."""

from __future__ import annotations

from typing import Any

# Bounded retention for per-profile caches, checkpoint stores and the unowned
# home-level directories, enforced by `python3 scripts/profile_retention.py --apply`
# (dry-run by default). Caches: evict entries older than max_age_days (probe
# HOMEs under cache/scratch: scratch_max_age_days) and, per profile, the oldest
# eligible entries until the profile fits max_profile_mb. cache/scratch also
# ages on its CONTENT (clock: content = newest file write under the entry;
# "dir" = the legacy entry-directory clock) and is capped separately per
# profile by scratch_cap_mb (0 disables). The content walk is bounded by
# content_walk_* (depth per entry, nodes and seconds per sweep); an entry whose
# walk is truncated falls back to the directory clock. Checkpoints: always
# keep the newest keep_last_projects projects and drop stale/over-ceiling ones.
# gc: install stores (live + the newest keep_installs) and unowned throwaway
# trees. Nothing younger than the min-age floor is touched; a database keeps its
# tree only while it is LIVE. See website/docs/user-guide/checkpoints-and-rollback.md.
RETENTION_DEFAULTS: dict[str, Any] = {
    "caches": {
        "max_age_days": 14,
        "scratch_max_age_days": 3,
        "min_age_hours": 6,
        "max_profile_mb": 2048,
        "clock": "content",
        "scratch_cap_mb": 1024,
        "content_walk_max_depth": 16,
        "content_walk_max_nodes": 400000,
        "content_walk_budget_seconds": 60.0,
    },
    "checkpoints": {
        "keep_last_projects": 5,
        "max_age_days": 7,
        "min_keep_hours": 12,
        "max_profile_mb": 500,
    },
    "gc": {
        "keep_installs": 2,
        "installs_min_age_hours": 6,
        "throwaway_max_age_days": 3,
        "throwaway_min_age_hours": 6,
        "sweep_installs": True,
        "sweep_throwaways": True,
    },
    # Bounded SessionStore retention (Option C, user-approved 2026-12-07):
    # a per-store byte ceiling that evicts the oldest ENDED sessions only
    # while ~/.hermes[/profiles/<name>]/state.db exceeds it.  Pinned, open,
    # archived and messaging sessions are never deleted; kanban.db is never
    # touched.  Dry-run by default; `scripts/session_store_retention.py
    # --apply` deletes, and only with `enabled: true` (or --force).
    "sessions": {
        "enabled": False,
        "max_store_mb": 1000,
        "min_age_days": 14,
        "headroom_mb": 8,
        "keep_sources": ["discord", "telegram", "slack", "whatsapp", "signal"],
        "root_backup_require": True,
        "root_backup_max_age_hours": 36,
        "root_backup_paths": ["/mnt/mainpc/hermes-backup", "~/.hermes/backups"],
        "root_backup_verify_integrity": True,
        # Per-store backstop override: `store_overrides.<store>` carries any of
        # max_store_mb / max_sessions / max_messages; a missing key inherits the
        # global value (max_sessions / max_messages unset = no row cap).  The
        # planner's age floor is never lowered by an override: it is the larger
        # of min_age_days and that store's own `sessions.retention_days`.
        # Overrides redistribute the fleet budget: the resolved per-store
        # ceilings must sum to <= max_store_mb x the number of configured
        # stores (validated on config load; an over-budget section is rejected).
        "store_overrides": {},
        # Per-store backup gate: every live prune (this tool and the gateway's
        # native auto-maintenance pass) must be preceded by a fresh, attested
        # backup of THAT store.  Root uses root_backup_*; a profile store uses
        # an off-SD Layer-2 snapshot copy under profile_backup_paths, attested
        # `quick_check=ok` in its PROFILE-STORES.json manifest entry.
        "store_backup_gate": {
            "enabled": True,
            "profile_backup_paths": ["/mnt/mainpc/hermes-backup"],
            "profile_backup_max_age_hours": 96,
            "profile_backup_verify": "attested_quick_check",
        },
    },
}
