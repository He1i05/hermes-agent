"""Default ``kanban`` worker-guardrail keys of config.yaml: per-run caps and checkpoint resume.

Comments are the user-facing docs of config.yaml. A worker over a per-run cap stops at the
next model call with a resume checkpoint (board comment + run event) instead of silently
truncating; guardrail stops are resumable checkpoints bounded by
``guardrail_max_continuations``.
"""

from __future__ import annotations

from typing import Any

KANBAN_WORKER_GUARDRAIL_DEFAULTS: dict[str, Any] = {
    # Hard per-run caps for dispatched Kanban workers (0 disables one cap). Checked
    # before every model call; at a cap the worker writes a resume checkpoint (board
    # comment + run event) and stops gracefully instead of silently truncating.
    "worker_budget": {
        "max_tokens": 8_000_000,
        "max_api_calls": 120,
        "max_tool_calls": 400,
        "max_wall_seconds": 3600,
        # Opt-in overrides keyed by worker profile / task workspace_kind; each entry maps a cap
        # name to a value (0 disables). Precedence: per_profile > per_workspace_kind > the
        # global caps above. No profile ships a raised value: tune only after the 24h
        # guardrail-stop measurement (`hermes kanban guardrail-report`).
        "per_profile": {},
        "per_workspace_kind": {},
    },
    # Hard context ceiling (tokens) enforced on worker requests. Over the ceiling the
    # worker compacts through the existing compressor; if it still does not fit it
    # checkpoints and stops instead of resending a growing prompt. 0 disables.
    "worker_context_ceiling_tokens": 160_000,
    # Worker guardrail stops (worker_budget / worker_context_ceiling) are resumable
    # checkpoints: the card requeues to ready without charging consecutive_failures, up to
    # this many continuations. The next guardrail stop past the bound parks the card
    # blocked + gave_up (guardrail_continuations_exhausted) for triage. 0 escalates the
    # first stop. Does not touch failure_limit or the worker caps above.
    "guardrail_max_continuations": 3,
}
