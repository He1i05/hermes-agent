"""Default ``kanban`` dispatch lifecycle keys of config.yaml.

Comments are the user-facing docs of config.yaml. The dispatcher ticks every N seconds, and a
planned gateway stop lets in-flight workers finish for a bounded grace window before requeuing
their cards as ``requeued_on_restart`` instead of booking them ``crashed``.
"""

from __future__ import annotations

from typing import Any

KANBAN_DISPATCH_DEFAULTS: dict[str, Any] = {
    # Seconds between dispatcher ticks. Lower = snappier pickup; higher = less SQL pressure.
    "dispatch_interval_seconds": 60,
    # On gateway shutdown/restart, let in-flight workers finish for this many seconds before
    # their cards are requeued as `requeued_on_restart` instead of being booked `crashed`.
    # Clamped to the stop watchdog leash (shutdown stays bounded). 0 = requeue immediately.
    "shutdown_drain_grace_seconds": 30,
}
