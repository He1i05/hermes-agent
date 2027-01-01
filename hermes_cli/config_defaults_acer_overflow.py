"""Default ``kanban.acer_overflow`` section of config.yaml (Stage 3 routing + Stage 4 gates).

DEFAULT OFF: absent/false leaves every dispatcher tick, cap, spawn and worker policy
byte-identical to v1.0.8 — no availability probe, no admission lease, no extra slot, no
``acer_overflow_*`` event.  The operator gate sets ``enabled: true``; overflow also requires an
explicit ``kanban.max_in_progress`` and a passing Pi memory guard.  ``roles`` is hard-clamped to
{builder, scout, reviewer}; wiki-keeper is never routed.
"""

from __future__ import annotations

from typing import Any

ACER_OVERFLOW_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "roles": ["builder", "scout", "reviewer"],
    # Extra global slots (clamp 0..2); effective extra = min(global_slots, routed_limit).
    "global_slots": 1,
    # Routed cards per eligible profile (clamp 0..1). Under pi_first this bounds only the
    # assignee's routed cards, never the Pi-local per-profile cap.
    "per_profile_slots": 1,
    # Routed cards allowed at once (clamp 0..2), then clamped by admission_lock /
    # acer_ssh_slice: 2 needs both acer_ssh_slice true and admission_lock false.
    "max_concurrent_acer_cards": 1,
    "probe_ttl_seconds": 60,
    "probe_backoff_max_seconds": 600,
    # Hard subprocess cap per endpoint attempt of the ordered availability probe.
    "probe_timeout_seconds": 4,
    "min_mem_available_mb": 1024,
    # Single source of the Acer SSH settings (host/port/user/key/remote root).
    "ssh_profile": "acer-worker",
    "state_file": "~/.hermes/state/acer-overflow/availability.json",
    # Require the body's explicit ``ACER-ELIGIBLE: yes`` line. Strict bool: only a literal
    # false lets an unmarked scratch card spill; every other eligibility gate still applies.
    "require_marker": True,
    # --- Stage 4 (design §5) ---
    # Pi-first spill: route only when Pi base capacity or the assignee's local cap is full.
    # Strict bool: only a literal false restores the Stage 3 eager routing.
    "pi_first": True,
    # Ordered endpoint probe/preflight preference (tokens lan, tunnel; lan dropped when
    # lan_host is blank or invalid).
    "endpoint_order": ["lan", "tunnel"],
    "lan_host": "192.168.8.231",
    "lan_port": 22,
    "lan_connect_timeout_seconds": 2.0,
    "tunnel_connect_timeout_seconds": 4.0,
    # Acer-side capacity gates from the probe sample (0 disables).
    "acer_min_mem_available_mb": 1536,
    "acer_max_load_per_core": 1.0,
    # Acquire the exclusive /run/acer-hermes/acer-hermes-job.lock lease per routed card.
    "admission_lock": True,
    # Require the Acer's acer-ssh.slice and user bus before routing (staged false until the
    # host is provisioned).
    "acer_ssh_slice": False,
    # Per-command scope limits recorded for the Acer shim limits file.
    "acer_memory_mb": 3072,
    "acer_cpu_quota": 150,
    "acer_tasks_max": 256,
    # Admission-lease holder TTL: effective is max(lease_ttl_seconds, max_runtime + 300).
    "lease_ttl_seconds": 14400,
    "lease_file": "~/.hermes/state/acer-overflow/leases.json",
}
