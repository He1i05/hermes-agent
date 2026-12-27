"""Default ``kanban.acer_overflow`` block (Stage 3 dynamic Acer overflow, spec §12).

Pure-data leaf module, like the ``config_defaults_*`` siblings.  DEFAULT OFF: absent/false
leaves every dispatcher tick, cap, spawn and worker policy byte-identical to v1.0.8
(no availability probe, no extra slot, no ``acer_overflow_*`` event).  The operator gate sets
``enabled: true``; overflow also requires an explicit ``kanban.max_in_progress`` and a passing
Pi memory guard.  ``roles`` is hard-clamped to ``{builder, scout}``; wiki-keeper is never routed.
"""

from typing import Any

ACER_OVERFLOW_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "roles": ["builder", "scout"],
    # Extra global slots (clamp 0..2); effective extra = min(global_slots, max_concurrent_acer_cards).
    "global_slots": 1,
    # Extra per-profile headroom for eligible roles only (clamp 0..1).
    "per_profile_slots": 1,
    # Routed cards allowed at once, counted from running `acer_overflow_spawn` events (clamp 0..2).
    "max_concurrent_acer_cards": 1,
    "probe_ttl_seconds": 60,
    "probe_backoff_max_seconds": 600,
    "probe_timeout_seconds": 4,
    "min_mem_available_mb": 1024,
    # Single source of the Acer SSH settings (host/port/user/key/remote root).
    "ssh_profile": "acer-worker",
    "state_file": "~/.hermes/state/acer-overflow/availability.json",
}
