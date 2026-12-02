"""The managed worker's close is drained and retried, and its failure frame names the cause.

Measured on this host (2026-12-01, load 4.5 on 4 cores): a child that had ALREADY delivered its
``result`` frame died in its own teardown with
``runtime_session_store.flush_token_counts -> WorkerPersistenceError('worker_receipt_timeout')``,
sent ``{'type': 'error', 'reason': 'managed_worker_failed'}`` and the owner booked the finished turn
``unknown``. Two things were wrong in the child:

* a persistence receipt the starved owner answered late failed the whole worker, and the outbox
  journal — the idempotent record of what the owner never acknowledged — was never re-driven; and
* the frame carried no cause, so every such loss read as an unexplained ``managed_worker_failed``.

``retry_pending`` is the idempotent primitive (an unanswered entry stays pending, keyed by its
sequence), so re-sending it cannot double-apply. The backoff is bounded and the exhaustion is named.
"""
import pytest

from agent import managed_worker


class _Store:
    """Stands in for ``runtime_session_store.SessionStore``'s outbox surface."""

    def __init__(self, retry_failures=0, finish_failures=0):
        self.retry_failures = retry_failures
        self.finish_failures = finish_failures
        self.retried = 0
        self.finished = 0

    def retry_pending(self):
        self.retried += 1
        if self.retried <= self.retry_failures:
            raise TimeoutError('worker_receipt_timeout')
        return []

    def finish(self):
        self.finished += 1
        if self.finished <= self.finish_failures:
            raise RuntimeError('worker_receipt_timeout')


@pytest.fixture
def ladders(monkeypatch):
    """Record the bounded-backoff parameters (and never wait them out).

    ``tests/agent/conftest.py`` collapses ``jittered_backoff`` to 0.0 for every agent test, so the
    recorded *parameters* — the ones that bound the ladder — are what this asserts, not the delay.
    """
    from agent import retry_utils

    calls = []

    def fake(attempt, *, base_delay=5.0, max_delay=120.0, jitter_ratio=0.5):
        calls.append((attempt, base_delay, max_delay))
        return 0.0

    monkeypatch.setattr(retry_utils, 'jittered_backoff', fake)
    monkeypatch.setattr(managed_worker.time, 'sleep', lambda _seconds: None)
    return calls


def test_drain_outbox_retries_with_bounded_backoff_then_succeeds(ladders):
    store = _Store(retry_failures=2)

    assert managed_worker.drain_outbox(store) == ''

    assert store.retried == 3, 'the drain must re-drive the journal until the owner answers'
    assert ladders == [
        (attempt, managed_worker.OUTBOX_DRAIN_BACKOFF_S, managed_worker.OUTBOX_DRAIN_BACKOFF_MAX_S)
        for attempt in (1, 2)
    ], 'one bounded backoff per failed attempt, none after the success'


def test_drain_outbox_is_bounded_and_returns_the_cause(ladders):
    store = _Store(retry_failures=99)

    assert managed_worker.drain_outbox(store) == 'worker_receipt_timeout'
    assert store.retried == managed_worker.OUTBOX_DRAIN_ATTEMPTS
    assert [attempt for attempt, _, _ in ladders] == [
        attempt for attempt in range(1, managed_worker.OUTBOX_DRAIN_ATTEMPTS)
    ]


def test_close_execution_drains_the_outbox_and_closes_for_real(ladders):
    store = _Store(retry_failures=0, finish_failures=1)

    managed_worker.close_execution(store)

    assert store.finished == 2, 'the drained journal must be closed again, not abandoned'
    assert store.retried == 1


def test_close_execution_names_the_cause_when_the_owner_stays_unreachable(ladders):
    store = _Store(retry_failures=99, finish_failures=99)

    with pytest.raises(managed_worker.WorkerPersistenceFailed) as raised:
        managed_worker.close_execution(store)

    assert raised.value.cause == 'worker_receipt_timeout'
    assert managed_worker.error_detail(raised.value) == 'worker_persistence:worker_receipt_timeout'


def test_error_detail_names_a_non_persistence_failure_by_type():
    assert managed_worker.error_detail(ValueError('managed_finish_timeout')) == 'worker_failure:ValueError'
