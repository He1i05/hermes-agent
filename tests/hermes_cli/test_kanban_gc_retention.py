"""Retention bounds for ``kanban gc``: a negative window builds a future cutoff
that matches every row; zero disables the sweep rather than deleting all."""
import argparse
import json
import os
import shutil
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_ops

@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    return tmp_path

def _done_task_with_old_event(conn):
    tid = kb.create_task(conn, title="finished")
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status='done' WHERE id=?", (tid,))
        conn.execute("UPDATE task_events SET created_at=0 WHERE task_id=?", (tid,))
    return tid

def _event_rows(conn, tid):
    return conn.execute(
        "SELECT count(*) FROM task_events WHERE task_id=?", (tid,)
    ).fetchone()[0]

def _old_log_file() -> Path:
    log_dir = kb.worker_logs_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    p = log_dir / "worker-1.log"
    p.write_text("log line")
    os.utime(p, (0, 0))
    return p

def _args(event_days=30, log_days=30, done_days=7, dry_run=False):
    return argparse.Namespace(event_retention_days=event_days,
                              log_retention_days=log_days,
                              done_retention_days=done_days,
                              dry_run=dry_run)

def test_gc_events_rejects_negative_window(board):
    with kbc.connect_closing() as conn:
        tid = _done_task_with_old_event(conn)
        with pytest.raises(ValueError, match="older_than_seconds"):
            kb.gc_events(conn, older_than_seconds=-86400)
        assert _event_rows(conn, tid) > 0

def test_gc_worker_logs_rejects_negative_window(board):
    log = _old_log_file()
    with pytest.raises(ValueError, match="older_than_seconds"):
        kb.gc_worker_logs(older_than_seconds=-86400)
    assert log.exists()

def _archived_scratch_workspace(conn) -> Path:
    tid = kb.create_task(conn, title="archived with workspace")
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET status='archived', workspace_kind='scratch' WHERE id=?",
            (tid,),
        )
    ws = kb.workspaces_root() / tid
    ws.mkdir(parents=True)
    (ws / "scratch.txt").write_text("keep me")
    return ws

@pytest.mark.parametrize(
    ("days", "expect_rc", "expect_kept"),
    [
        pytest.param(-1, 2, True, id="negative-refuses"),
        pytest.param(0, 0, True, id="zero-disables"),
        pytest.param(30, 0, False, id="positive-collects"),
    ],
)
def test_cmd_gc_retention_bounds(board, days, expect_rc, expect_kept):
    """Invalid retention must refuse before ANY sweep: the (unconditional)
    workspace collection runs first in the command body, so the archived
    scratch workspace surviving the negative case proves ordering, not just
    event/log preservation. Valid values (0 or positive) let it run."""
    with kbc.connect_closing() as conn:
        tid = _done_task_with_old_event(conn)
        ws = _archived_scratch_workspace(conn)
    log = _old_log_file()
    assert kanban_ops._cmd_gc(_args(event_days=days, log_days=days)) == expect_rc
    with kbc.connect_closing() as conn:
        assert (_event_rows(conn, tid) > 0) is expect_kept
    assert log.exists() is expect_kept
    assert (ws / "scratch.txt").exists() is (expect_rc != 0)

@pytest.mark.parametrize(
    ("days", "expected"),
    [
        pytest.param("-1", "must be >= 0", id="negative-blocked"),
        pytest.param("0", "GC complete", id="zero-disables"),
    ],
)
def test_slash_kanban_gc_retention_bounds(board, days, expected):
    """``/kanban gc`` from a chat session uses the same argparse type as the
    shell command: ``-1`` is rejected by the parser type before ``_cmd_gc``
    runs (usage error); ``0`` parses, reaches ``_cmd_gc``, and disables the
    sweep."""
    from hermes_cli import kanban
    with kbc.connect_closing() as conn:
        tid = _done_task_with_old_event(conn)
    log = _old_log_file()
    out = kanban.run_slash(f"gc --event-retention-days {days} --log-retention-days {days}")
    assert expected in out
    with kbc.connect_closing() as conn:
        assert _event_rows(conn, tid) > 0
    assert log.exists()


def test_cmd_gc_never_removes_the_workspaces_root_itself(board):
    # A scratch task whose workspace_path is the managed root itself (reachable via
    # kanban_create) must never make gc wipe every other task's scratch dir.
    root = kb.workspaces_root()
    sibling = root / "t_other"
    sibling.mkdir(parents=True)
    (sibling / "work.txt").write_text("another task's scratch", encoding="utf-8")
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="archived scratch")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='archived', workspace_kind='scratch', "
                "workspace_path=? WHERE id=?",
                (str(root), tid),
            )
    assert kanban_ops._cmd_gc(_args()) == 0
    assert (sibling / "work.txt").exists()


def test_shared_workspace_resolved_once_per_check(board, monkeypatch):
    from hermes_cli import kanban_db_workspace as kbw

    shared = kb.workspaces_root() / "shared"
    shared.mkdir(parents=True)
    with kbc.connect_closing() as conn:
        for i in range(5):
            kb.create_task(conn, title=str(i), workspace_kind="dir", workspace_path=str(shared))
        seen, resolve = [], Path.resolve

        def counted(path, *args, **kwargs):
            if path == shared:
                seen.append(path)
            return resolve(path, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", counted)
        for exclude in (True, False):
            seen.clear()
            assert not kbw._conn_uses_path(conn, "old", str(shared.parent / "free"), exclude_task_id=exclude)
            assert seen == [shared]
            assert kbw._conn_uses_path(conn, "old", kbw._path_key(shared.resolve()), exclude_task_id=exclude)


def _shared_scratch(conn) -> tuple[str, str, Path]:
    archived = kb.create_task(conn, title="archived sharer")
    live = kb.create_task(conn, title="live sharer")
    shared = kb.workspaces_root() / "shared-scratch"
    shared.mkdir(parents=True)
    (shared / "note.txt").write_text("still needed", encoding="utf-8")
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET status='archived', workspace_kind='scratch', "
            "workspace_path=? WHERE id=?",
            (str(shared), archived),
        )
        conn.execute(
            "UPDATE tasks SET status='ready', workspace_kind='scratch', "
            "workspace_path=? WHERE id=?",
            (str(shared), live),
        )
    return archived, live, shared


def _deferred_reasons(conn, task_id: str) -> list:
    rows = conn.execute(
        "SELECT payload FROM task_events WHERE task_id=? AND kind=? ORDER BY id",
        (task_id, "workspace_cleanup_deferred_shared"),
    ).fetchall()
    return [json.loads(r["payload"])["reason"] for r in rows]


def test_gc_keeps_nested_live_workspace_until_last_user_finishes(board):
    with kbc.connect_closing() as conn:
        archived, live, parent = _shared_scratch(conn)
        child = parent / "build" / "worker"
        child.mkdir(parents=True)
        note = child / "draft.txt"
        note.write_text("live work", encoding="utf-8")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET workspace_path=? WHERE id=?", (str(child), live))
    assert kanban_ops._cmd_gc(_args()) == 0
    assert note.read_text(encoding="utf-8") == "live work"
    with kbc.connect_closing() as conn:
        assert _deferred_reasons(conn, archived) == ["shared"]
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='done' WHERE id=?", (live,))
    assert kanban_ops._cmd_gc(_args()) == 0
    assert not parent.exists()


def test_gc_does_not_confuse_a_common_prefix_with_a_child(board):
    with kbc.connect_closing() as conn:
        _, live, parent = _shared_scratch(conn)
        sibling = parent.with_name(parent.name + "-other")
        sibling.mkdir()
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET workspace_path=? WHERE id=?", (str(sibling), live))
    assert kanban_ops._cmd_gc(_args()) == 0
    assert sibling.exists() and not parent.exists()


def test_cmd_gc_keeps_a_scratch_dir_a_live_task_still_uses(board):
    from hermes_cli import kanban_db_workspace as kbw

    with kbc.connect_closing() as conn:
        archived, _live, shared = _shared_scratch(conn)
    assert kanban_ops._cmd_gc(_args()) == 0
    assert (shared / "note.txt").read_text(encoding="utf-8") == "still needed"
    with kbc.connect_closing() as conn:
        assert _deferred_reasons(conn, archived) == ["shared"]
    # Once the dir is gone there is nothing to defer: no scan, no new event.
    shutil.rmtree(shared)
    with kbc.connect_closing() as conn:
        kbw._cleanup_workspace(conn, archived)
        assert _deferred_reasons(conn, archived) == ["shared"]


def test_cmd_gc_sweeps_done_workspaces_past_the_threshold_only(board):
    """Done cards age out ``--done-retention-days`` after completion; live statuses never."""
    import time

    now = int(time.time())
    created = {}
    with kbc.connect_closing() as conn:
        for status, completed_at in (
            ("done", now - 10 * 86400),
            ("done", now - 1 * 86400),
            ("in_progress", now - 10 * 86400),
            ("review", now - 10 * 86400),
            ("todo", None),
        ):
            tid = kb.create_task(conn, title=f"{status} workspace")
            with kb.write_txn(conn):
                conn.execute(
                    "UPDATE tasks SET status=?, workspace_kind='scratch', completed_at=?,"
                    " workspace_path=? WHERE id=?",
                    (status, completed_at, str(kb.workspaces_root() / tid), tid),
                )
            ws = kb.workspaces_root() / tid
            ws.mkdir(parents=True)
            (ws / "note.txt").write_text("scratch", encoding="utf-8")
            created[(status, completed_at)] = ws

    assert kanban_ops._cmd_gc(_args(done_days=7)) == 0

    assert not created[("done", now - 10 * 86400)].exists()
    for key in (("done", now - 1 * 86400), ("in_progress", now - 10 * 86400),
                ("review", now - 10 * 86400), ("todo", None)):
        assert created[key].is_dir(), key


def test_cmd_gc_done_retention_zero_disables_the_done_sweep(board):
    import time

    now = int(time.time())
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="old done")
        ws = kb.workspaces_root() / tid
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='done', workspace_kind='scratch', completed_at=?,"
                " workspace_path=? WHERE id=?",
                (now - 90 * 86400, str(ws), tid),
            )
        ws.mkdir(parents=True)
        (ws / "note.txt").write_text("scratch", encoding="utf-8")

    assert kanban_ops._cmd_gc(_args(done_days=0)) == 0
    assert ws.is_dir()


def test_cleanup_workspace_keeps_scratch_when_other_boards_cannot_be_listed(board, monkeypatch):
    """A named board's live task uses the dir; if boards cannot be listed, refuse the delete."""
    from hermes_cli import kanban_db_workspace as kbw

    kb.create_board("other")
    shared = kb.workspaces_root() / "cross-board"
    shared.mkdir(parents=True)
    (shared / "note.txt").write_text("still needed", encoding="utf-8")
    with kbc.connect_closing() as conn:
        archived = kb.create_task(conn, title="archived on default")
    with kbc.connect_closing(board="other") as other:
        live = kb.create_task(other, title="live on other")
    for board_slug, task_id, status in ((None, archived, "archived"), ("other", live, "ready")):
        with kbc.connect_closing(board=board_slug) as conn, kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status=?, workspace_kind='scratch', workspace_path=? WHERE id=?",
                (status, str(shared), task_id),
            )
    # Real scan: the other board's live task holds the dir, under a different
    # id and under the very id being cleaned up (boards mint ids independently).
    with kbc.connect_closing() as conn:
        kbw._cleanup_workspace(conn, archived)
    assert (shared / "note.txt").exists()
    with kbc.connect_closing(board="other") as other, kb.write_txn(other):
        other.execute("UPDATE tasks SET id=? WHERE id=?", (archived, live))
    with kbc.connect_closing() as conn:
        kbw._cleanup_workspace(conn, archived)
        assert _deferred_reasons(conn, archived) == ["shared", "shared"]
    assert (shared / "note.txt").exists()

    # Nobody holds it any more, but the boards cannot be listed: fail closed.
    with kbc.connect_closing(board="other") as other, kb.write_txn(other):
        other.execute("UPDATE tasks SET status='done' WHERE id=?", (archived,))
    real_iterdir = Path.iterdir

    def iterdir(self):
        if self.name == "boards":
            raise PermissionError("boards dir unreadable")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    with kbc.connect_closing() as conn:
        kbw._cleanup_workspace(conn, archived)
        assert _deferred_reasons(conn, archived) == ["shared", "shared", "unknown"]
    assert (shared / "note.txt").read_text(encoding="utf-8") == "still needed"


def test_gc_events_dry_run_counts_without_deleting(board):
    with kbc.connect_closing() as conn:
        tid = _done_task_with_old_event(conn)
        before = _event_rows(conn, tid)
        assert kb.gc_events(conn, older_than_seconds=0, dry_run=True) >= before
    with kbc.connect_closing() as conn:
        assert _event_rows(conn, tid) == before
        assert kb.gc_events(conn, older_than_seconds=0) >= before
    with kbc.connect_closing() as conn:
        assert _event_rows(conn, tid) == 0


def test_gc_worker_logs_dry_run_counts_without_unlinking(board):
    log = _old_log_file()
    assert kb.gc_worker_logs(older_than_seconds=0, dry_run=True) == 1
    assert log.exists()
    assert kb.gc_worker_logs(older_than_seconds=0) == 1
    assert not log.exists()


def test_cmd_gc_dry_run_reports_the_plan_and_deletes_nothing(board, capsys):
    """``--dry-run`` runs the sweep's exact predicates, prints the plan, deletes nothing.

    A scheduled caller (the nightly disk reaper) passes ``--dry-run`` through; if
    any write leaked here a dry run of the reaper would start reaping the board.
    """
    import time

    now = int(time.time())
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="old done")
        ws = kb.workspaces_root() / tid
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='done', workspace_kind='scratch', completed_at=?,"
                " workspace_path=? WHERE id=?",
                (now - 30 * 86400, str(ws), tid),
            )
        ws.mkdir(parents=True)
        (ws / "note.txt").write_text("scratch", encoding="utf-8")
        # A second done row pointing at the same dir: the plan must list it once.
        twin = kb.create_task(conn, title="old done twin")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='done', workspace_kind='scratch', completed_at=?,"
                " workspace_path=? WHERE id=?",
                (now - 30 * 86400, str(ws), twin),
            )
        event_tid = _done_task_with_old_event(conn)
        events_before = _event_rows(conn, event_tid)
    log = _old_log_file()

    assert kanban_ops._cmd_gc(_args(dry_run=True)) == 0
    out = capsys.readouterr().out
    assert "GC dry run:" in out
    assert "would remove" in out and str(ws) in out
    assert out.count(str(ws)) == 1, out
    # Nothing was deleted or unlinked.
    assert (ws / "note.txt").exists()
    assert log.exists()
    with kbc.connect_closing() as conn:
        assert _event_rows(conn, event_tid) == events_before

    # The same plan applied for real still does the work.
    assert kanban_ops._cmd_gc(_args()) == 0
    assert not ws.exists()
    assert not log.exists()


def test_slash_kanban_gc_dry_run_stays_dry(board):
    """``/kanban gc --dry-run`` reaches ``_cmd_gc`` with the flag, not a usage error."""
    from hermes_cli import kanban

    with kbc.connect_closing() as conn:
        tid = _done_task_with_old_event(conn)
        events_before = _event_rows(conn, tid)
    log = _old_log_file()
    out = kanban.run_slash("gc --dry-run")
    assert "GC dry run" in out
    assert log.exists()
    with kbc.connect_closing() as conn:
        assert _event_rows(conn, tid) == events_before


def test_worktree_preserve_reason_is_conservative_outside_a_linked_worktree(tmp_path):
    """A plain directory is never reported removable: the sweep does not guess."""
    from hermes_cli import kanban_db_workspace as kbw

    plain = tmp_path / "plain"
    plain.mkdir()
    assert kbw.worktree_preserve_reason(str(plain)) == "not a linked worktree of a normal repo"
    assert kbw.worktree_preserve_reason(str(tmp_path / "missing")) == "not a directory"


def test_cmd_gc_dry_run_reports_a_preserved_worktree_instead_of_a_removal(
        board, capsys, monkeypatch):
    """The plan mirrors the real worktree predicate: a tree the sweep keeps says so.

    ``_cleanup_worktree_workspace`` preserves dirty/unpushed worktrees, so a dry
    run that printed "would clean" for one would promise a removal that the real
    pass (e.g. the nightly reaper's) never performs.
    """
    import time

    from hermes_cli import kanban_db_workspace as kbw

    now = int(time.time())
    wt = board / "wt-tree"
    wt.mkdir()
    (wt / "work.txt").write_text("unpushed", encoding="utf-8")
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="done worktree")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='done', workspace_kind='worktree', completed_at=?,"
                " workspace_path=?, branch_name=? WHERE id=?",
                (now - 30 * 86400, str(wt), f"wt/{tid}", tid),
            )
    monkeypatch.setattr(kbw, "worktree_preserve_reason", lambda path: "unpushed commits")

    assert kanban_ops._cmd_gc(_args(dry_run=True)) == 0
    out = capsys.readouterr().out
    assert "would keep worktree" in out and str(wt) in out, out
    assert "would clean worktree" not in out
    assert "0 workspace(s)" in out
    assert (wt / "work.txt").exists()


def test_cmd_gc_reports_a_workspace_it_cannot_remove(board, capsys, monkeypatch):
    """A root-owned leftover must not make the sweep look clean.

    Dockerised actor runs write their scratch as root, so the profile user's
    rmtree fails with EACCES. ``ignore_errors=True`` used to hide that: the run
    printed "0 workspace(s) removed" and the directory stayed forever.
    """
    import shutil as shutil_mod
    import time

    now = int(time.time())
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="root owned")
        ws = kb.workspaces_root() / tid
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='done', workspace_kind='scratch', completed_at=?,"
                " workspace_path=? WHERE id=?",
                (now - 30 * 86400, str(ws), tid),
            )
        ws.mkdir(parents=True)
        (ws / "root.txt").write_text("root", encoding="utf-8")

    def _denied(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(shutil_mod, "rmtree", _denied)
    assert kanban_ops._cmd_gc(_args()) == 0
    captured = capsys.readouterr()
    assert "could not remove" in captured.err and str(ws) in captured.err
    assert "1 workspace(s) refused" in captured.out, captured.out

