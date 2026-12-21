"""A transient ADMISSION refusal is retried with bounded backoff; its exhaustion is named.

Measured 2026-12-02 01:17: a managed worker exited rc=1 with
``Kanban owner refused: storage_unavailable`` — the owner's ``owner_admitted`` write lost the board
lock (the board is the cross-profile dispatch bus, busy timeout up to 120 s) — and the card was
re-booked as host loss with ``consecutive_failures`` untouched.

Nothing was admitted, and ``kanban.run`` writes its ``owner_admitted`` marker once per attempt, so
asking again meets the marker and resumes the same session: a retry cannot double-submit. It must
also not be an unbounded loop — the ladder is bounded and its exhaustion carries a specific
diagnostic that is NOT host-loss vocabulary, so the crash sweep charges the card's budget instead of
parking it as an unexplained ``execution unknown``.
"""
import asyncio
import contextlib
import json
from pathlib import Path

import pytest
from websockets.protocol import State

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_worker_client
from hermes_cli.gateway_client import GatewayClient


class _Owner:
    """Answers ``kanban.run`` with ``refusals`` board-availability errors, then one terminal receipt."""

    state = State.OPEN  # GatewayClient.rpc reads the socket state before it sends

    def __init__(self, refusals: int):
        self.refusals = refusals
        self.inbox, self.sent = asyncio.Queue(), []

    async def send(self, raw):
        req = json.loads(raw)
        self.sent.append(req)
        if req['method'] != 'kanban.run':
            return
        attempts = sum(1 for frame in self.sent if frame['method'] == 'kanban.run')
        if attempts <= self.refusals:
            answer = {'id': req['id'], 'error': {'code': -32000, 'message': 'storage_unavailable'}}
        else:
            answer = {'id': req['id'], 'result': {
                'session_id': 's1', 'receipt': {'status': 'terminal', 'admission_id': 'a1'}}}
        await self.inbox.put(json.dumps(answer))

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.inbox.get()


@pytest.fixture
def owner_connect(monkeypatch):
    """``connect_gateway`` handing out one already-answered-as-configured owner."""

    def install(owner):
        @contextlib.asynccontextmanager
        async def _client():
            async with GatewayClient(owner) as client:
                yield client

        monkeypatch.setattr('hermes_cli.gateway_client.connect_gateway', lambda *a, **k: _client())
        return owner

    return install


@pytest.fixture
def ladder(monkeypatch):
    """Record the backoff ladder (and never wait it out)."""
    recorded = []

    def fake(attempt, *, base_delay=5.0, max_delay=120.0, jitter_ratio=0.5):
        recorded.append((attempt, base_delay, max_delay))
        return 0.0

    monkeypatch.setattr('agent.retry_utils.jittered_backoff', fake)
    return recorded


@pytest.fixture(autouse=True)
def _worker_result(monkeypatch):
    """The receipt's exit code comes from the board, not from this test."""
    from gateway import session_kanban

    monkeypatch.setattr(session_kanban, 'worker_result',
                        lambda db, params: {'exit_code': 0, 'last_output': 'done'})


def _params():
    return {'board': 'b', 'task_id': 't1', 'run_id': 1, 'claim_lock': 'lock'}


def test_a_transient_admission_refusal_is_retried_on_the_wider_ladder(owner_connect, ladder, tmp_path):
    owner = owner_connect(_Owner(refusals=2))

    rc = asyncio.run(kanban_worker_client.run(_params(), str(tmp_path / 'kanban.db')))

    assert rc == 0, 'the retried admission must run the turn, not fail the worker'
    assert [frame['method'] for frame in owner.sent] == ['kanban.run'] * 3
    assert ladder == [
        (attempt, kanban_worker_client.ADMISSION_REFUSAL_BASE_S, kanban_worker_client.ADMISSION_REFUSAL_MAX_S)
        for attempt in (1, 2)
    ], 'the refusal ladder starts at the board-lock scale, not the redial scale'


def test_exhausted_admission_retries_name_the_cause_and_admit_nothing(owner_connect, ladder, tmp_path):
    owner = owner_connect(_Owner(refusals=99))

    with pytest.raises(Exception) as raised:
        asyncio.run(kanban_worker_client.run(_params(), str(tmp_path / 'kanban.db')))

    message = str(raised.value)
    assert f'refused {kanban_worker_client.ADMISSION_REFUSAL_ATTEMPTS + 1} times' in message
    assert 'nothing was admitted' in message
    assert 'storage_unavailable' in message
    assert 'Kanban execution unknown' not in message, (
        'an exhausted admission is not a lost execution: the card must be charged, not host-parked'
    )
    assert len([frame for frame in owner.sent if frame['method'] == 'kanban.run']) == (
        kanban_worker_client.ADMISSION_REFUSAL_ATTEMPTS + 1
    )
    assert len(ladder) == kanban_worker_client.ADMISSION_REFUSAL_ATTEMPTS


def test_a_permission_refusal_is_never_retried(owner_connect, ladder, tmp_path):
    class _Denied(_Owner):
        async def send(self, raw):
            req = json.loads(raw)
            self.sent.append(req)
            await self.inbox.put(json.dumps({'id': req['id'], 'error': {'message': 'permission_denied'}}))

    owner = owner_connect(_Denied(refusals=99))

    with pytest.raises(Exception) as raised:
        asyncio.run(kanban_worker_client.run(_params(), str(tmp_path / 'kanban.db')))

    assert 'permission_denied' in str(raised.value)
    assert len(owner.sent) == 1, 'the owner’s final word must fail the worker at once'
    assert ladder == []


@pytest.fixture
def claimed_board(tmp_path, monkeypatch):
    """A real board with one claimed run for this worker to adopt its pid on.

    ``_submit`` registers the worker on the board (``_register_worker``) before it
    contacts the owner, and that step resolves ``HERMES_KANBAN_DB`` strictly: a worker
    must never fabricate an empty board at a missing path (an sqlite connect there
    would succeed, ``adopt_worker_pid`` would then call the run "reclaimed", and the
    worker would exit 0 with no trailer while the real queue never heard of it).
    Drives ``_submit`` end to end through a board that exists.
    """
    for key in ("HERMES_HOME", "HERMES_KANBAN_HOME", "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD",
                "HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_CLAIM_LOCK"):
        monkeypatch.delenv(key, raising=False)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.init_db()
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="stale owner discovery", assignee="default")
        claimed = kb.claim_task(conn, tid, ttl_seconds=60)
    assert claimed is not None
    return claimed, db_path


def test_stale_owner_discovery_refusal_waits_instead_of_exiting(claimed_board, monkeypatch, ladder, capsys):
    """``Gateway inaccessible: service_manager_unavailable`` is the host's owner unit mid-restart,
    not the card's failure: the worker stays inside its owner wait (the same doctrine that makes a
    draining owner waitable) instead of printing ``Kanban owner refused`` and exiting rc 1."""
    from hermes_cli.gateway_client import GatewayUnavailableError

    claimed, db_path = claimed_board
    owner = _Owner(refusals=0)
    attempts = []

    @contextlib.asynccontextmanager
    async def _client():
        attempts.append(1)
        if len(attempts) <= 2:
            raise GatewayUnavailableError('Gateway inaccessible: service_manager_unavailable',
                                          'inaccessible', 'service_manager_unavailable')
        async with GatewayClient(owner) as client:
            yield client

    monkeypatch.setattr('hermes_cli.gateway_client.connect_gateway', lambda *a, **k: _client())
    for key, value in (('HERMES_KANBAN_BOARD', 'default'), ('HERMES_KANBAN_TASK', claimed.id),
                       ('HERMES_KANBAN_RUN_ID', str(claimed.current_run_id)),
                       ('HERMES_KANBAN_CLAIM_LOCK', claimed.claim_lock),
                       ('HERMES_KANBAN_DB', str(db_path))):
        monkeypatch.setenv(key, value)

    rc = kanban_worker_client._submit()

    assert rc == 0, 'the recovered owner runs the attempt; the card keeps its failure budget'
    assert len(attempts) == 3, 'two discovery refusals, then the successor'
    assert 'Kanban owner refused' not in capsys.readouterr().err
