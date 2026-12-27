"""Task claims, not caller-supplied launch policy, authorize Kanban execution."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def test_claim_freezes_task_policy_and_rejects_forgery(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from gateway.session_contract import SessionActor
    from persistence.core.errors import AuthorityRefusal
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env', lambda name: str(tmp_path) if name == 'default' else str(tmp_path / name))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'pyproject.toml').write_text('[project]\nname = "task"\n')  # a code worktree
    from contextlib import closing
    kb.create_board('owned')  # explicit creation; connect() never creates a board (#43243)
    with closing(connect(board='owned')) as conn:
        task_id = kb.create_task(conn, title='Owned acceptance', body='Goal criteria', assignee='default',
            workspace_kind='dir', workspace_path=str(workspace), skills=['owned-skill'], goal_mode=True,
            goal_max_turns=3, model_override='loop-model', provider_override='custom')
        kb.recompute_ready(conn)
        task = kb.claim_task(conn, task_id)
    actor = SessionActor('owner', str(tmp_path), frozenset({'session:create'}), 'transport')
    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=str(tmp_path)), actor=actor, native_owner=True)
    params = dict(board='owned', task_id=task.id, run_id=task.current_run_id, claim_lock=task.claim_lock)
    from gateway.session_kanban import build_kanban_policy
    config = {'model': {'default': 'loop-model', 'provider': 'custom'}, 'platform_toolsets': {'cli': ['terminal', 'file']},
              'agent': {'coding_context': 'focus'}}  # the worktree must not collapse a worker into the coding posture
    policy, _secrets = build_kanban_policy(connection, params, config)
    context = json.loads(policy.kanban_json)
    assert policy.source == 'kanban' and policy.cwd == str(workspace)
    assert policy.model == task.model_override and policy.provider == task.provider_override
    assert {'kanban', 'terminal', 'file'} <= set(policy.toolsets)
    assert context['task_id'] == task.id and context['run_id'] == task.current_run_id
    assert context['board'] == 'owned' and context['claim_lock'] == task.claim_lock
    assert context['skills'] == ['owned-skill'] and context['goal_mode'] and context['goal_max_turns'] == 3
    assert context['accept_hooks'] is True and 'Goal criteria' in context['goal_text']
    for changed in ({'run_id': task.current_run_id + 1}, {'board': 'foreign'}, {'claim_lock': 'forged'}, {'cwd': '/tmp'}):
        with pytest.raises(AuthorityRefusal):
            build_kanban_policy(connection, params | changed, config)
    connection.native_owner = False
    with pytest.raises(AuthorityRefusal, match='permission_denied'):
        build_kanban_policy(connection, params, config)
    from gateway.session_policy import build_policy
    with pytest.raises(AuthorityRefusal, match='invalid_params'):
        build_policy({'source': 'kanban', 'cwd': str(workspace)}, config)


@pytest.mark.parametrize('mode', ['complete', 'timeout', 'rate_limit', 'billing', 'crash'])
def test_real_dispatcher_lifecycle(tmp_path, mode):
    import os
    from tests.gateway.fixtures.local_recovery_probe import child_env, run_probe
    repo = Path(__file__).resolve().parents[2]
    env = child_env()
    env.update(HOME=str(tmp_path / 'home'), USERPROFILE=str(tmp_path / 'home'), HERMES_HOME=str(tmp_path / 'state'), PYTHONPATH=str(repo), KANBAN_PROBE_MODE=mode)
    result = run_probe(Path(__file__).parent / 'fixtures' / 'kanban_owner_probe.py',
                       env=env, cwd=repo, timeout=240)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((tmp_path / 'state' / 'receipt.json').read_text())
    print(json.dumps(receipt))
    if mode != 'complete':
        assert receipt['task_status'] == 'ready'
        return
    assert receipt['task_status'] == 'done' and receipt['source'] == 'kanban'
    assert receipt['tools'] and receipt['task_context'] and receipt['skill_context'] and receipt['hook_effect']
    assert receipt['admissions'] == 1 and receipt['retry_same_session']
    assert receipt['goal_continuation'] and receipt['stable_prefix']
    print(json.dumps(receipt))


def test_late_launcher_cannot_stamp_replacement_claim(tmp_path, monkeypatch):
    from contextlib import closing
    from hermes_cli import kanban_db as kb, kanban_db_dispatch as dispatch
    from hermes_cli.kanban_db_connect import connect
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    kb.create_board('owned')  # explicit creation; connect() never creates a board (#43243)
    with closing(connect(board='owned')) as conn:
        tid = kb.create_task(conn, title='Owned race', assignee='default')
        old = kb.claim_task(conn, tid)
        kb.block_task(conn, tid, reason='replace claim', expected_run_id=old.current_run_id)
        kb.unblock_task(conn, tid)
        new = kb.claim_task(conn, tid)
        dispatch._set_worker_pid(conn, tid, 424242, run_id=old.current_run_id, claim_lock=old.claim_lock)
        assert kb.get_task(conn, tid).worker_pid is None
        assert conn.execute('SELECT worker_pid FROM task_runs WHERE id=?', (new.current_run_id,)).fetchone()[0] is None


def test_claim_reclaimed_before_admission_marker_is_refused(tmp_path, monkeypatch):
    """A claim that stops being current between policy/session creation and the marker
    transaction is refused: no owner_admitted row, no resume, no submit."""
    import asyncio
    from contextlib import closing
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from gateway.session_contract import SessionActor
    from persistence.core.errors import AuthorityRefusal
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env', lambda name: str(tmp_path) if name == 'default' else str(tmp_path / name))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    kb.create_board('owned')  # explicit creation; connect() never creates a board (#43243)
    with closing(connect(board='owned')) as conn:
        task_id = kb.create_task(conn, title='Owned race', assignee='default', workspace_kind='dir', workspace_path=str(workspace))
        kb.recompute_ready(conn)
        old = kb.claim_task(conn, task_id)
    config = {'model': {'default': 'loop-model', 'provider': 'custom'}, 'platform_toolsets': {'cli': ['terminal']}}
    _stub_gateway_config(monkeypatch, config)
    calls = []
    def create_local_session(authority, actor, params, *, trusted_policy=None, trusted_secrets=None):
        # Another process reclaims the task while the owner session is being created.
        with closing(connect(board='owned')) as conn:
            kb.block_task(conn, task_id, reason='replace claim', expected_run_id=old.current_run_id)
            kb.unblock_task(conn, task_id)
            kb.claim_task(conn, task_id)
        return SimpleNamespace(session_id='owner-session', profile_id=str(tmp_path))
    monkeypatch.setattr('gateway.session_local.create_local_session', create_local_session)
    async def submit(actor, submission, **kwargs):
        calls.append(('submit', submission))
    async def resume(ref, params):
        calls.append(('resume', ref))
    authority = SimpleNamespace(profile_id=str(tmp_path), persistence=storage_handle(tmp_path), submit=submit)
    actor = SessionActor('owner', str(tmp_path), frozenset({'session:create'}), 'transport')
    connection = SimpleNamespace(authority=authority, actor=actor, native_owner=True, resume=resume)
    params = dict(board='owned', task_id=task_id, run_id=old.current_run_id, claim_lock=old.claim_lock)
    from gateway.session_kanban import run_task
    with pytest.raises(AuthorityRefusal, match='stale_kanban_claim'):
        asyncio.run(run_task(connection, params))
    assert calls == []
    with closing(connect(board='owned')) as conn:
        assert conn.execute("SELECT count(*) FROM task_events WHERE task_id=? AND kind='owner_admitted'", (task_id,)).fetchone()[0] == 0


def _stub_gateway_config(monkeypatch, config):
    """Install the owner's config without importing ``gateway.run``.

    Only its config loader is wanted, and ``gateway.run``'s import-time interrupted-update probe
    stats the checkout's git dir — from a linked worktree nested under the default install that is
    real-home I/O, which ``tests/home_io_guard`` refuses. For ``run_task``'s
    ``from gateway.run import _load_gateway_config`` the stub is equivalent.
    """
    import sys
    import types
    module = types.ModuleType('gateway.run')
    module._load_gateway_config = lambda: config
    monkeypatch.setitem(sys.modules, 'gateway.run', module)


@pytest.fixture
def owned_card(tmp_path, monkeypatch):
    """A claimed card on its own board plus the owner connection ``run_task`` drives."""
    from contextlib import closing
    from gateway.session_contract import AdmissionReceipt, SessionActor, SessionRef
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from persistence_assembly import profile_scope

    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    for name in ('HERMES_KANBAN_DB', 'HERMES_DELEGATED_CHILD', 'HERMES_KANBAN_TASK',
                 'HERMES_KANBAN_BOARD', 'HERMES_KANBAN_RUN_ID', 'HERMES_KANBAN_CLAIM_LOCK'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env', lambda name: str(tmp_path) if name == 'default' else str(tmp_path / name))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    kb.create_board('owned')
    with closing(connect(board='owned')) as conn:
        task_id = kb.create_task(conn, title='Owned acceptance', assignee='default',
                                 workspace_kind='dir', workspace_path=str(workspace))
        kb.recompute_ready(conn)
        task = kb.claim_task(conn, task_id)
    config = {'model': {'default': 'loop-model', 'provider': 'custom'},
              'platform_toolsets': {'cli': ['terminal']}}
    _stub_gateway_config(monkeypatch, config)
    ref = SessionRef(str(tmp_path), 'owner-session')

    def create(authority, actor, params, *, trusted_policy, trusted_secrets):
        return ref

    monkeypatch.setattr('gateway.session_local.create_local_session', create)

    async def submit(actor, submission, **kwargs):
        return AdmissionReceipt('admission', ref, 1, 'queued', None, 1, None)

    async def resume(resumed, params):
        pass

    authority = SimpleNamespace(profile_id=str(tmp_path), submit=submit,
                                persistence=SimpleNamespace(scope=profile_scope(home=tmp_path),
                                                            sessions=SimpleNamespace(get=lambda sid: None)))
    actor = SessionActor('owner', str(tmp_path), frozenset({'session:create'}), 'transport')
    connection = SimpleNamespace(authority=authority, actor=actor, native_owner=True, resume=resume)
    params = dict(board='owned', task_id=task.id, run_id=task.current_run_id, claim_lock=task.claim_lock)
    return SimpleNamespace(task=task, params=params, connection=connection, ref=ref, config=config,
                           workspace=workspace, board_db=kb.kanban_db_path(board='owned'))


def _binding_frame(card):
    context = {'board': 'owned', 'task_id': card.task.id, 'run_id': card.params['run_id'],
               'claim_lock': card.params['claim_lock'], 'db': str(card.board_db),
               'workspace': str(card.workspace), 'workspaces_root': str(card.workspace),
               'profile': 'default', 'branch': None, 'tenant': None, 'goal_mode': False,
               'goal_max_turns': 0, 'max_runtime_seconds': None}
    return {'policy': {'source': 'kanban', 'kanban_json': json.dumps(context)}}


def test_admission_refreshes_the_claim_lease(owned_card):
    """An attempt already admitted to this session (a retry after the marker committed) whose
    claim has reached its TTL is re-stamped at admission, not left lapsed for
    ``release_stale_claims`` to reclaim out from under the owner."""
    import asyncio
    import time
    from contextlib import closing
    from gateway.session_kanban import run_task
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect

    task, params = owned_card.task, owned_card.params
    request_id = 'kanban:' + json.dumps([params['board'], task.id, params['run_id']], separators=(',', ':'))
    with closing(connect(board='owned')) as conn, kb.write_txn(conn):
        conn.execute('UPDATE tasks SET claim_expires = ? WHERE id = ?', (int(time.time()) - 1, task.id))
        kb._append_event(conn, task.id, 'owner_admitted',
                         {'session_id': owned_card.ref.session_id, 'request_id': request_id},
                         run_id=params['run_id'])

    result = asyncio.run(run_task(owned_card.connection, params))

    assert result['session_id'] == owned_card.ref.session_id
    with closing(connect(board='owned')) as conn:
        expires = conn.execute('SELECT claim_expires FROM tasks WHERE id = ?', (task.id,)).fetchone()[0]
    assert expires > int(time.time()) + 60, 'the admitted attempt must hold a fresh lease'


def test_bind_rebinds_a_lapsed_but_still_ours_claim(owned_card, monkeypatch):
    """The interpreter binds after the owner's admission; a lease that lapsed in between is
    re-asserted (same run, same claim lock) instead of refusing a live attempt."""
    import os
    import time
    from contextlib import closing
    from unittest.mock import patch
    from gateway import session_kanban
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect

    with closing(connect(board='owned')) as conn, kb.write_txn(conn):
        conn.execute('UPDATE tasks SET claim_expires = ? WHERE id = ?',
                     (int(time.time()) - 1, owned_card.task.id))
    monkeypatch.setattr(session_kanban, '_watch_submitter', lambda *a, **k: None)
    monkeypatch.chdir(owned_card.workspace)
    with patch.dict(os.environ):
        session_kanban.bind_worker_context(_binding_frame(owned_card))

    with closing(connect(board='owned')) as conn:
        expires = conn.execute('SELECT claim_expires FROM tasks WHERE id = ?',
                               (owned_card.task.id,)).fetchone()[0]
        kinds = [row[0] for row in conn.execute('SELECT kind FROM task_events WHERE task_id = ?',
                                                (owned_card.task.id,))]
    assert expires > int(time.time()) + 60, 'binding must re-stamp the lease it was handed'
    assert 'worker_bound' in kinds


def test_bind_worker_context_exports_active_run_started_at(owned_card, monkeypatch):
    """Scout defect D2: the gateway-bound worker learns the dispatcher's run start anchor."""
    import os
    from contextlib import closing
    from unittest.mock import patch
    from gateway import session_kanban
    from hermes_cli.kanban_db_connect import connect

    task, params = owned_card.task, owned_card.params
    with closing(connect(board='owned')) as conn:
        run_started = conn.execute('SELECT started_at FROM task_runs WHERE id = ?',
                                   (params['run_id'],)).fetchone()[0]
    monkeypatch.setattr(session_kanban, '_watch_submitter', lambda *a, **k: None)
    monkeypatch.chdir(owned_card.workspace)
    with patch.dict(os.environ):
        os.environ.pop('HERMES_KANBAN_RUN_STARTED_AT', None)
        session_kanban.bind_worker_context(_binding_frame(owned_card))
        assert os.environ['HERMES_KANBAN_RUN_STARTED_AT'] == str(int(run_started))
        assert os.environ['HERMES_KANBAN_RUN_ID'] == str(params['run_id'])
    assert task.id == params['task_id']


def test_bind_refuses_only_after_a_real_takeover(owned_card, monkeypatch):
    """Same run id, different claim lock is a successor's takeover: the late interpreter refuses,
    and the refusal names the predicate instead of reporting a bare code."""
    import os
    from contextlib import closing
    from unittest.mock import patch
    from gateway import session_kanban
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from persistence.core.errors import AuthorityRefusal

    with closing(connect(board='owned')) as conn, kb.write_txn(conn):
        conn.execute("UPDATE tasks SET claim_lock = 'another-owner' WHERE id = ?", (owned_card.task.id,))
    monkeypatch.setattr(session_kanban, '_watch_submitter', lambda *a, **k: None)
    monkeypatch.chdir(owned_card.workspace)

    with patch.dict(os.environ), pytest.raises(AuthorityRefusal) as refused:
        session_kanban.bind_worker_context(_binding_frame(owned_card))

    assert refused.value.reason == 'stale_kanban_claim'
    assert refused.value.field == 'claim_lock'
    assert 'another-owner' in refused.value.detail


def test_stale_claim_names_the_failed_predicate(owned_card):
    """A refusal from the read-only policy gate names the check that fired, so the next field
    occurrence is attributable instead of a bare ``stale_kanban_claim``."""
    from contextlib import closing
    from gateway.session_kanban import build_kanban_policy
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from persistence.core.errors import AuthorityRefusal

    with closing(connect(board='owned')) as conn, kb.write_txn(conn):
        conn.execute("UPDATE tasks SET claim_lock = 'another-owner' WHERE id = ?", (owned_card.task.id,))

    with pytest.raises(AuthorityRefusal) as refused:
        build_kanban_policy(owned_card.connection, owned_card.params, owned_card.config)

    assert refused.value.reason == 'stale_kanban_claim'
    assert refused.value.field == 'claim_lock'
    assert 'another-owner' in refused.value.detail
