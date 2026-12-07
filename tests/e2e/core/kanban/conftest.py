"""Unconditional teardown for the real-process kanban board harness.

The boards in this package spawn real dispatchers, real workers and detached gateways. Their
cleanup is owned by this finalizer, not by the test body, so a failed assertion, an aborted test or
an early ``pytest.exit`` still stops every scope and kills every gateway the board created — keyed
on the board's own task ids and its own ``HERMES_HOME``, never on a name pattern that could reach a
production unit or the live gateway.
"""

from __future__ import annotations

import contextlib
import os
import signal

import pytest

from tests.e2e.core.kanban import _helpers


@contextlib.contextmanager
def _sigterm_closes_boards():
    """A SIGTERM mid-test still closes the boards: pytest runs no finalizers on a signal.

    Restores the previous disposition and re-raises, so the process still dies the way the caller
    intended; only the cleanup in between is ours.
    """
    previous = signal.getsignal(signal.SIGTERM)

    def _handler(signum, _frame):
        try:
            _helpers.close_all_boards()
        finally:
            signal.signal(signum, previous if callable(previous) else signal.SIG_DFL)
            os.kill(os.getpid(), signum)

    if previous is not signal.SIG_IGN:
        signal.signal(signal.SIGTERM, _handler)
    try:
        yield
    finally:
        if signal.getsignal(signal.SIGTERM) is _handler:
            signal.signal(signal.SIGTERM, previous)


@pytest.fixture(autouse=True)
def _close_kanban_boards(request):
    # The live-system guard refuses a mutating `systemctl` verb against any `hermes-*` unit unless
    # the test node lists the unit it owns; hand it the set this harness registers right before it
    # stops a scope its own board created.
    request.node.live_system_guard_owned_units = _helpers.guard_owned_units()
    with _sigterm_closes_boards():
        yield
    _helpers.close_all_boards()
