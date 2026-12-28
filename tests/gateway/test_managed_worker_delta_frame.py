"""The owner's frame pump accepts a well-formed delta frame and rejects malformed ones.

Regression: ``_pump`` compared ``set(frame) == {'type': 'text'}`` (a set containing a tuple)
instead of the two keys ``{'type', 'text'}``, so every real delta frame fell through to
``invalid_worker_frame`` and lost the turn. Same typo class as cd6f6cd967.
"""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.session_authority import LiveSession, SessionAuthority, admission_row
from gateway.session_managed_worker import _pump
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


class _ScriptedWorker:
    def __init__(self, frames):
        self.frames = list(frames)
        self.sent = []
        self.stop_cause = None
        self.handed_off = False

    async def next_frame(self, timeout, *, ack):
        if not self.frames:
            raise AssertionError('worker ran out of scripted frames')
        return self.frames.pop(0)

    def send(self, frame):
        self.sent.append(frame)


def _harness(tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    epoch = db.runtime.begin_epoch(instance_id='owner')
    runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False))
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner', epoch=epoch,
                                 persistence=db)
    seed_session(db, 's', 'cli')
    events = []
    live = authority.sessions['s'] = LiveSession(SimpleNamespace(platform=Platform.LOCAL, user_id='human'), 'route')
    live.event_stream.observers.add(events.append)
    db.admissions.admit(epoch=epoch, principal_id='human', session_id='s', request_id='r',
                        payload={'text': 'go'})
    row = admission_row(db.admissions.claim(epoch=epoch, session_id='s'))
    ref = SimpleNamespace(session_id='s')
    authority._stamp_claim(ref, live, row)
    events.clear()
    return db, authority, ref, row, events


def test_delta_frame_is_published_and_result_settles_cleanly(tmp_path):
    db, authority, ref, row, events = _harness(tmp_path)
    try:
        worker = _ScriptedWorker([
            {'type': 'delta', 'text': 'hello'},
            {'type': 'result', 'result': {'final_response': 'hello'}},
            {'type': 'finished'},
        ])
        scope = {'session_id': 's', 'execution_id': row.get('execution_id') or 'exec', 'pid': 1}
        process = SimpleNamespace(wait=lambda timeout=None: 0)

        response = asyncio.run(_pump(authority, ref, row, worker, process, scope))

        assert response == 'hello'
        assert worker.sent == [{'type': 'finish'}]
        assert authority.pending_results[row['admission_id']]['result']['final_response'] == 'hello'
        deltas = [e['params']['payload'] for e in events if e['params']['type'] == 'message.delta']
        assert len(deltas) == 1
        assert deltas[0]['text'] == 'hello'
    finally:
        db.close()


@pytest.mark.parametrize('frame', [
    {'type': 'delta', 'text': 'hi', 'extra': 1},
    {'type': 'delta', 'text': 123},
])
def test_malformed_delta_frame_is_refused(tmp_path, frame):
    db, authority, ref, row, _ = _harness(tmp_path)
    try:
        worker = _ScriptedWorker([frame])
        scope = {'session_id': 's', 'execution_id': row.get('execution_id') or 'exec', 'pid': 1}
        with pytest.raises(AuthorityRefusal) as excinfo:
            asyncio.run(_pump(authority, ref, row, worker, SimpleNamespace(wait=lambda timeout=None: 0), scope))
        assert excinfo.value.reason == 'invalid_worker_frame'
    finally:
        db.close()
