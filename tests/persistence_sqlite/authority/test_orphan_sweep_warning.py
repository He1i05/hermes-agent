"""A refused orphan sweep is a quiet skip, not a writer-owner WARNING.

``sweep_orphaned_completions`` is best-effort (its callers already swallow and debug-log a refused
sweep). When the writer is busy past the ledger's lock wait it must return an empty result without
emitting the alarming ``in-process writer mutex unavailable`` WARNING.
"""

from __future__ import annotations

import logging

import pytest

from persistence.sqlite.authority import coordination
from tests.persistence_sqlite.authority.test_coordination_delegations import NOW, _ready


def test_refused_sweep_write_warns_nothing_and_returns_empty(backend, scope_a, monkeypatch, caplog):
    coord = _ready(backend, scope_a, [])
    monkeypatch.setattr(coordination, "LEDGER_PATIENCE_S", 0.05)
    holder = coord._store.holder()
    holder._lock.acquire()
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            result = coord.sweep_orphaned_completions(now=NOW, dead_owners=frozenset())
    finally:
        holder._lock.release()

    assert result == ()
    assert "in-process writer mutex unavailable" not in caplog.text
