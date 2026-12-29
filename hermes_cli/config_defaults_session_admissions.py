"""Default ``sessions`` admission keys: boot-sweep grace and settled-admission retention."""

from __future__ import annotations

from typing import Any

# Boot sweep of stale session admissions: a lost turn (unknown, or dangling queued input)
# whose owning boot is gone and whose session has been idle at least this many days settles
# interrupted at gateway startup — never replayed — so its FIFO is not paused forever.
# 0 disables the grace sweep (kanban attempts, unattended deliveries and chat messages
# still settle through the unattended-unknown boot recovery).
# Retention for terminal session_admissions rows and their stored results: the automatic
# maintenance pass (sessions.auto_prune: true only; auto_archive alone does not prune admission
# rows) deletes settled admission rows older than this many days in bounded batches, and its
# VACUUM trigger counts them. Minimum 8 (the 7-day exact-retry horizon is never pruned); 0, None,
# bool or a value below 8 is treated as disabled, not an error.
SESSION_ADMISSION_DEFAULTS: dict[str, Any] = {
    "stale_admission_grace_days": 7,
    "admission_retention_days": 30,
}
