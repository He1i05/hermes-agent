"""A managed turn whose child failed its own cleanup AFTER delivering the result frame keeps its
answer. ``finished`` is only the child's durability ack: an outbox flush or store close that dies
after the ``result`` frame (a starved owner loop times the receipt out with
``worker_receipt_timeout``) must not book a delivered turn as a lost ``unknown`` execution.

Measured on 2026-12-01 (load 4.5 on 4 cores): ``task_runs`` 3762/3764/3765/3766 all booked
``crashed`` with ``managed worker lost: managed_worker_failed`` while the submitter printed
``Kanban execution unknown; retained by owner``; the child traces end in
``runtime_session_store.flush_token_counts -> WorkerPersistenceError('worker_receipt_timeout')``.

Real child process, real SQLite authority — the same harness as
``test_managed_worker_finished_exit.py``, whose invariant this extends to the error frame.
"""
import asyncio
import subprocess
import sys
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionActor, SessionRef

CHILD = """
import json, os, sys, psutil
from hermes_cli.process_identity import worker_birth
me = psutil.Process()
out = os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0)
def send(frame):
    out.write((json.dumps(frame) + '\\n').encode())
send({'type': 'hello', 'pid': me.pid, 'birth': worker_birth(me), 'ancestors': [p.pid for p in me.parents()[:3]]})
for line in sys.stdin.buffer:
    frame = json.loads(line)
    if 'version' in frame:
        send({'type': 'result', 'result': {'final_response': 'CLEANUP_ANSWER', 'model': 'm'}})
    elif frame == {'type': 'finish'}:
        # The turn's result is already delivered; this is the child's own teardown failing.
        send(%(error_frame)s)
        break
"""

#: The frame today's child sends (``managed_worker.py::main``), and the one it sends once the
#: persistence cause is named. Both arrive AFTER an accepted ``result``.
ERROR_FRAMES = {
    'bare': {'type': 'error', 'reason': 'managed_worker_failed'},
    'named': {'type': 'error', 'reason': 'managed_worker_failed',
              'detail': 'worker_persistence:worker_receipt_timeout'},
}


def _run_shape(tmp_path, monkeypatch, shape):
    from gateway import session_managed_worker as managed
    from gateway.session_authority import LiveSession, SessionAuthority, admission_row
    from gateway.session_contract import Submission
    from gateway.session_policy import build_policy
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, 's', 'test')
    runner = SimpleNamespace(_draining=False, _cached_agent_for=lambda route: None,
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='i',
                                 epoch=db.runtime.begin_epoch(instance_id='i'),
                                 persistence=open_persistence(profile_scope(home=tmp_path)))
    authority.sessions['s'] = LiveSession(SimpleNamespace(platform=None, user_id='human', chat_id='c'), 'route')
    actor = SessionActor('human', 'owned', frozenset({'session:submit', 'session:control'}), 'cli')
    ref = SessionRef('owned', 's')
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    spawned = []

    class Child(subprocess.Popen):
        def __init__(self, args, **kw):
            super().__init__([sys.executable, '-c', CHILD % {'error_frame': repr(ERROR_FRAMES[shape])}], **kw)
            spawned.append(self)

    monkeypatch.setattr(managed.subprocess, 'Popen', Child)
    policy = build_policy({'cwd': str(tmp_path), 'model': 'm'}, {}, profile_terminal=False)

    async def scenario():
        await authority.submit(actor, Submission('turn', ref, {'text': 'go'}, 'queue'))
        row = admission_row(db.admissions.claim(epoch=authority.epoch, session_id='s'))
        authority._stamp_claim(ref, authority.sessions['s'], row)  # the drain's claim stamp
        async with asyncio.timeout(40):
            return row, await managed.execute_managed(authority, ref, row, policy)

    with db, authority.persistence:
        row, response = asyncio.run(scenario())
        status = db.admissions.get(admission_id=row['admission_id']).status
    return row, response, status, authority, spawned


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('shape', sorted(ERROR_FRAMES))
def test_cleanup_failure_after_the_result_frame_keeps_the_turn(tmp_path, monkeypatch, shape):
    row, response, status, authority, spawned = _run_shape(tmp_path, monkeypatch, shape)
    assert response == 'CLEANUP_ANSWER'
    captured = authority.pending_results[row['admission_id']]
    assert captured['result']['final_response'] == 'CLEANUP_ANSWER'
    assert status == 'started', 'a delivered result was booked unknown because the child cleanup died'
    assert spawned[0].poll() is not None, 'close() did not reap the worker'

    # The submitter reads this admission through prompt.receipt; 'unknown' is what makes it exit 1
    # with 'Kanban execution unknown; retained by owner'.
    assert status != 'unknown'
