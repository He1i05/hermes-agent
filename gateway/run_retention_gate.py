"""Per-store backup gate for the gateway's state.db housekeeping pass.

Split out of ``gateway/run.py`` (moved code, no behaviour change) so the facade stays
under its file-size cap while the retention gate keeps its own topic module.
"""

from __future__ import annotations

from typing import Optional


def _state_db_backup_gate(scope) -> Optional[str]:
    """Why the per-store backup gate refuses a live native pass, or ``None`` when it passes.

    ``sessions.auto_prune`` deletes rows, so every live write is gated on a
    fresh, attested backup of THAT store (root: ``retention.sessions.root_backup_*``;
    a profile: the Layer-2 ``PROFILE-STORES.json`` attestation).  A refusing
    gate performs no prune and stamps no throttle, so the next tick retries.
    """
    from hermes_cli.config import load_config as _load_full_config
    from hermes_cli.session_store_retention import StoreTarget, policy_from_config, store_backup_gate

    retention = _load_full_config().get("retention") or {}
    section = retention.get("sessions") if isinstance(retention, dict) else None
    try:
        policy = policy_from_config(section)
    except ValueError as exc:
        return f"invalid retention.sessions config: {exc}"
    target = StoreTarget(name=scope.name, home=scope.profile_dir,
                         db_path=scope.profile_dir / "state.db",
                         is_root=scope.name == "default")
    gate = store_backup_gate(target, policy)
    if gate.checked and not gate.ok:
        return gate.reason or "backup gate failed"
    return None
