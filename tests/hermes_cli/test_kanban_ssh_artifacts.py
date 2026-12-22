"""Stage 2 SSH completion artifacts: fetch declared remote files into the local shadow workspace."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_ssh_artifacts as artifacts

_REMOTE_ROOT = "/srv/hermes-work/kanban"


class _FakePopen:
    def __init__(self, payload: bytes, stderr: bytes = b"", returncode: int = 0):
        self.stdout = io.BytesIO(payload)
        self.stderr = io.BytesIO(stderr)
        self.returncode = returncode
        self.killed = False

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.killed = True


def _tar_bytes(files: dict[str, bytes], *, symlinks: dict[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
        for name, target in (symlinks or {}).items():
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            archive.addfile(info)
    return buf.getvalue()


@pytest.fixture
def ssh_task(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir()
    workspaces = tmp_path / "workspaces"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / "kanban-home"))
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", str(workspaces))
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_SSH_HOST", "127.0.0.1")
    monkeypatch.setenv("TERMINAL_SSH_USER", "hermes-runner")
    monkeypatch.setenv("TERMINAL_SSH_PORT", "22222")
    monkeypatch.setenv("TERMINAL_SSH_REMOTE_WORKSPACE_ROOT", _REMOTE_ROOT)
    monkeypatch.delenv("HERMES_KANBAN_FALLBACK_BACKEND", raising=False)
    kb.init_db()
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="artifacts", assignee="builder", workspace_kind="scratch")
        workspace = kb.workspaces_root() / tid
        workspace.mkdir(parents=True)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET workspace_path = ? WHERE id = ?", (str(workspace), tid))
        yield {
            "conn": conn,
            "tid": tid,
            "workspace": workspace,
            "remote_ws": f"{_REMOTE_ROOT}/{tid}",
        }


def _patch_popen(monkeypatch, payload: bytes, seen: list[list[str]] | None = None):
    def fake_popen(argv, **_kwargs):
        if seen is not None:
            seen.append(list(argv))
        return _FakePopen(payload)

    monkeypatch.setattr(artifacts.subprocess, "Popen", fake_popen)


def test_complete_fetches_remote_artifact_to_attachments(ssh_task, monkeypatch):
    workspace = ssh_task["workspace"]
    declared = workspace / "out" / "report.md"
    seen: list[list[str]] = []
    _patch_popen(monkeypatch, _tar_bytes({"out/report.md": b"hello-artifact"}), seen)

    ok = kb.complete_task(
        ssh_task["conn"], ssh_task["tid"], summary="done", result="done",
        metadata={"artifacts": [str(declared)]},
    )

    assert ok is True
    assert seen and f"tar -cf - -C {ssh_task['remote_ws']} -- out/report.md" in seen[0][-1]
    row = ssh_task["conn"].execute(
        "SELECT filename, stored_path, size FROM task_attachments WHERE task_id = ?",
        (ssh_task["tid"],),
    ).fetchone()
    assert row is not None
    assert row["filename"] == "report.md"
    assert Path(row["stored_path"]).read_bytes() == b"hello-artifact"
    assert row["size"] == len(b"hello-artifact")


def test_request_review_fetches_remote_artifact(ssh_task, monkeypatch):
    declared = f"{ssh_task['remote_ws']}/report.md"
    seen: list[list[str]] = []
    _patch_popen(monkeypatch, _tar_bytes({"report.md": b"review-artifact"}), seen)

    ok = kb.request_review(
        ssh_task["conn"], ssh_task["tid"], summary="ready for review",
        metadata={"artifacts": [declared]}, reviewer="scout",
    )

    assert ok is True
    task = kb.get_task(ssh_task["conn"], ssh_task["tid"])
    assert task is not None and task.status == "review"
    row = ssh_task["conn"].execute(
        "SELECT filename, stored_path FROM task_attachments WHERE task_id = ?",
        (ssh_task["tid"],),
    ).fetchone()
    assert row is not None and row["filename"] == "report.md"
    assert Path(row["stored_path"]).read_bytes() == b"review-artifact"
    events = ssh_task["conn"].execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'review_requested'",
        (ssh_task["tid"],),
    ).fetchall()
    assert events and row["stored_path"] in events[-1]["payload"]


def test_fetch_rejects_traversal_and_symlinks(ssh_task, monkeypatch):
    workspace = ssh_task["workspace"]
    conn, tid = ssh_task["conn"], ssh_task["tid"]

    def forbidden_popen(*_args, **_kwargs):
        raise AssertionError("declared traversal must fail before ssh")

    monkeypatch.setattr(artifacts.subprocess, "Popen", forbidden_popen)
    with pytest.raises(kb.ArtifactPreservationError, match=r"\.\."):
        artifacts.fetch_ssh_completion_artifacts(
            conn, tid, {"artifacts": [f"{workspace}/../escape.md"]},
        )

    _patch_popen(monkeypatch, _tar_bytes({"../escape.md": b"nope"}))
    with pytest.raises(kb.ArtifactPreservationError, match="outside the declared set"):
        artifacts.fetch_ssh_completion_artifacts(
            conn, tid, {"artifacts": [str(workspace / "report.md")]},
        )
    assert not (workspace.parent / "escape.md").exists()

    _patch_popen(monkeypatch, _tar_bytes({}, symlinks={"report.md": "/etc/passwd"}))
    with pytest.raises(kb.ArtifactPreservationError, match="not a regular file"):
        artifacts.fetch_ssh_completion_artifacts(
            conn, tid, {"artifacts": [str(workspace / "report.md")]},
        )
    assert not (workspace / "report.md").exists()


def test_fetch_enforces_attachment_max_bytes(ssh_task, monkeypatch):
    monkeypatch.setattr(kb, "KANBAN_ATTACHMENT_MAX_BYTES", 8)
    _patch_popen(monkeypatch, _tar_bytes({"report.md": b"0123456789"}))

    with pytest.raises(kb.ArtifactPreservationError, match="exceeds"):
        artifacts.fetch_ssh_completion_artifacts(
            ssh_task["conn"], ssh_task["tid"],
            {"artifacts": [str(ssh_task["workspace"] / "report.md")]},
        )
    assert not (ssh_task["workspace"] / "report.md").exists()


def test_fetch_noop_for_local_backend(ssh_task, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    metadata = {"artifacts": [str(ssh_task["workspace"] / "report.md")]}
    monkeypatch.setattr(artifacts.subprocess, "Popen",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no ssh for local")))

    result = artifacts.fetch_ssh_completion_artifacts(ssh_task["conn"], ssh_task["tid"], metadata)

    assert result is metadata
    assert "ssh_workspace" not in result


def test_declared_remote_path_maps_to_local(ssh_task, monkeypatch):
    remote_declared = f"{ssh_task['remote_ws']}/report.md"
    metadata = {"artifacts": [remote_declared]}
    _patch_popen(monkeypatch, _tar_bytes({"report.md": b"mapped-artifact"}))

    result = artifacts.fetch_ssh_completion_artifacts(ssh_task["conn"], ssh_task["tid"], metadata)

    local_path = ssh_task["workspace"] / "report.md"
    assert result is not None
    assert result["artifacts"] == [str(local_path)]
    assert local_path.read_bytes() == b"mapped-artifact"
    assert result["ssh_workspace"] == {
        "remote_workspace": ssh_task["remote_ws"],
        "fetched": ["report.md"],
    }
    assert metadata["artifacts"] == [remote_declared]
