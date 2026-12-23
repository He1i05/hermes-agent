"""Pruning settled admission rows past the retention window, with the mark-based clock the settled-result
compaction keeps on the open connection (an admission row carries no timestamp).

A call at least ``MARK_INTERVAL_S`` after the last mark records ``[now, newest seq]`` and tracks each unsettled
admission once in ``waiting``, exactly as ``_settled_results`` does. A terminal admission row (never an unsettled
one, never a ``steering`` result awaiting its settle) is pruned once an aged mark shows it settled, together with
its stored result and recorded wait in the same write. Bounded to ``MAX_ROWS`` rows per call so a write transaction
stays short on a multi-GB store.
"""

from __future__ import annotations

import json
import time

from persistence.authority.vocabulary import RETRY_HORIZON_S, STEERING

from ..authority._runtime import WAIT_PREFIX
from ..conversation._store.terminal import RESULT_PREFIX
from ._settled_results import _due, _ready_waiting, _record_mark, _state

__all__ = ["MAX_ROWS", "MIN_RETENTION_DAYS", "STATE_KEY", "prune_settled_admissions", "pruning_due"]

STATE_KEY = 'gateway.admission.retention.v1'
MAX_ROWS = 200
#: A retention shorter than the exact-retry horizon would prune a row a caller can still replay: 7 days + 1.
MIN_RETENTION_DAYS = int(RETRY_HORIZON_S // 86400) + 1


def _retention_seconds(retention_days):
    """The retention window in seconds, or ``None`` when the knob disables (or is too short to be safe)."""
    if retention_days is None or isinstance(retention_days, bool) or retention_days < MIN_RETENTION_DAYS:
        return None
    return float(retention_days) * 86400.0


def _prune_row(conn, seq, admission_id):
    """Delete one terminal admission row (re-checked under the write) and its stored result and recorded wait."""
    deleted = conn.execute("DELETE FROM session_admissions WHERE seq=? AND status='terminal'", (seq,)).rowcount
    if deleted:
        conn.execute('DELETE FROM state_meta WHERE key IN (?,?)', (RESULT_PREFIX + admission_id, WAIT_PREFIX + admission_id))
    return deleted


def pruning_due(conn, retention_days=30, *, now=None):
    """True when :func:`prune_settled_admissions` has a mark to record or a row to visit; a read only."""
    older_than = _retention_seconds(retention_days)
    if older_than is None:
        return False
    now = time.time() if now is None else now
    state = _state(conn, STATE_KEY)
    mark_due, aged = _due(state, now, older_than)
    return mark_due or (aged is not None and state['seq'] < aged[1]) or bool(_ready_waiting(state, now, older_than))


def prune_settled_admissions(conn, retention_days=30, *, now=None, max_rows=MAX_ROWS):
    """Prune at most *max_rows* terminal admission rows settled more than *retention_days* ago, with
    their stored results and recorded waits, in the caller's write transaction. Returns the number of
    rows pruned: 0 without a write when nothing is due or *retention_days* is disabled (0/None) or
    below :data:`MIN_RETENTION_DAYS`. A non-terminal row and a ``steering`` result are never touched.
    """
    older_than = _retention_seconds(retention_days)
    if older_than is None:
        return 0
    now = time.time() if now is None else now
    state = _state(conn, STATE_KEY)
    before = json.dumps(state)
    mark_due, aged = _due(state, now, older_than)
    if mark_due:
        _record_mark(conn, state, now)
        aged = _due(state, now, older_than)[1]
    waiting, visited, pruned = state['waiting'], 0, 0

    def full():
        return visited >= max_rows

    if aged is not None:
        state['marks'] = state['marks'][state['marks'].index(aged):]
        fresh = conn.execute(
            "SELECT seq, admission_id FROM session_admissions WHERE seq>? AND seq<=? AND status='terminal' "
            "AND outcome IS NOT ? ORDER BY seq LIMIT ?", (state['seq'], aged[1], STEERING, max_rows)).fetchall()
        for seq, admission_id in fresh:
            if full():
                break
            state['seq'] = seq
            if str(seq) not in waiting:
                visited += 1
                pruned += _prune_row(conn, seq, admission_id)
        else:
            if len(fresh) < max_rows:
                state['seq'] = aged[1]
    for seq in _ready_waiting(state, now, older_than):
        if full():
            break
        visited += 1
        row = conn.execute("SELECT admission_id, status='terminal' AND outcome IS NOT ? FROM session_admissions "
                           "WHERE seq=?", (STEERING, seq)).fetchone()
        if row is not None and not row[1]:
            waiting[str(seq)] = None
            continue
        del waiting[str(seq)]
        if row is not None:
            pruned += _prune_row(conn, seq, row[0])
    after = json.dumps(state)
    if after != before:
        conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                     (STATE_KEY, after))
    return pruned
