"""The dispatcher exports the active run's start so the worker wall checkpoint aligns.

Scout defect D2: ``enforce_max_runtime`` SIGTERMs at
``task_runs.started_at + max_runtime_seconds``; the worker's graceful wall stop must be
measured from the same instant (``HERMES_KANBAN_RUN_STARTED_AT``), not from agent init.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def test_default_spawn_exports_active_run_started_at(tmp_path, monkeypatch):
    import terminal_backends.local as local_backend

    # Keep the spawn-env build local: from a linked worktree under ~/.hermes the real
    # ``build_subprocess_env`` resolves the Hermes bin dir through the real home (blocked by
    # tests/home_io_guard); this test asserts the run-start anchor env, not the env plumbing.
    monkeypatch.setattr(
        local_backend, "build_subprocess_env",
        lambda *a, **k: {"PATH": "/bin", "HOME": str(tmp_path / "home")},
    )

    home = tmp_path / ".hermes"
    (home / "profiles" / "w").mkdir(parents=True)
    (home / "profiles" / "w" / "config.yaml").write_text("toolsets:\n  - kanban\n", encoding="utf-8")
    (home / "config.yaml").write_text("toolsets:\n  - kanban\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    db_path = home / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
    kb.init_db(db_path=db_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(
            conn, title="anchor", assignee="w", workspace_kind="scratch",
        )
        claimed = kb.claim_task(conn, tid, claimer="Visoriu27:1")
        assert claimed is not None and claimed.current_run_id is not None
        our_task = kb.get_task(conn, tid)
        run_row = conn.execute(
            "SELECT started_at FROM task_runs WHERE id = ? AND task_id = ?",
            (our_task.current_run_id, tid),
        ).fetchone()
        assert run_row is not None

    captured: dict = {}

    class FakeProc:
        pid = 4242

    def fake_popen(cmd, *args, **kwargs):
        captured["env"] = dict(kwargs.get("env") or {})
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    assert kbd._default_spawn(our_task, str(workspace)) == 4242
    env = captured["env"]
    assert env["HERMES_KANBAN_RUN_ID"] == str(our_task.current_run_id)
    assert env["HERMES_KANBAN_RUN_STARTED_AT"] == str(int(kb._to_epoch(run_row["started_at"])))
