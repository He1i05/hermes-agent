"""Completion-time fetch of declared artifacts from a mapped SSH kanban workspace.

For an ssh worker profile with ``terminal.ssh_remote_workspace_root`` and
``terminal.ssh_sync_files: false`` the terminal/file tools run on the SSH target, while the
Pi-local scratch directory stays the worker's cwd and attachment anchor.  A declared
``metadata["artifacts"]`` path may name either the local shadow path or the mapped remote
path; this module pulls only those declared files out of the mapped remote workspace with one
``ssh`` + ``tar`` stream into the local shadow workspace, so the existing completion staging
can persist them as task attachments.  Everything else (local/other backends, profiles without
a remote root, non-managed workspaces) is a no-op.
"""

from __future__ import annotations

import contextlib
import os
import posixpath
import shlex
import sqlite3
import subprocess
import tarfile
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Optional

from hermes_cli.kanban_ssh_preflight import ssh_base_argv


def _ssh_artifact_settings() -> Optional[dict[str, Any]]:
    """SSH settings for the active terminal config, or None when not an ssh mapped profile."""
    from tools.terminal_tool import _get_env_config

    cfg = _get_env_config()
    if str(cfg.get("env_type") or "").strip().lower() != "ssh":
        return None
    remote_root = str(cfg.get("ssh_remote_workspace_root") or "").strip()
    if not remote_root:
        return None
    try:
        port = int(cfg.get("ssh_port", 22))
    except (TypeError, ValueError):
        port = 22
    return {
        "host": str(cfg.get("ssh_host") or "").strip(),
        "user": str(cfg.get("ssh_user") or "").strip(),
        "port": port,
        "key": str(cfg.get("ssh_key") or "").strip(),
        "remote_root": remote_root,
    }


def _relative_under(path: str, base: str) -> Optional[str]:
    """Lexical path of *path* inside *base* (prefix boundary), else None.

    Rejects relative paths, ``..`` segments and the base directory itself.
    """
    if not path or not base or not posixpath.isabs(path):
        return None
    if any(part == ".." for part in path.split("/")):
        return None
    norm = posixpath.normpath(path)
    base_norm = posixpath.normpath(base)
    if norm == base_norm:
        return None
    prefix = base_norm.rstrip("/") + "/"
    if not norm.startswith(prefix):
        return None
    rel = norm[len(prefix):]
    if not rel or rel == ".." or rel.startswith("../"):
        return None
    return rel


def _validated_member_rel(name: str, allowed: set[str]) -> Optional[str]:
    """Map one tar member name onto an allowed relative path, or None when invalid."""
    if not isinstance(name, str):
        return None
    text = name.removeprefix("./")
    if not text or text.startswith("/") or "\\" in text or "\x00" in text:
        return None
    parts = PurePosixPath(text).parts
    if not parts or any(part == ".." for part in parts):
        return None
    norm = "/".join(parts)
    return norm if norm in allowed else None


def _store_regular_file(source: Any, dest: Path, max_bytes: int, rel: str) -> None:
    """Write one extracted regular file beside *dest* and atomically replace it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp")
    written = 0
    try:
        with tmp.open("xb") as out:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise _kb.ArtifactPreservationError(
                        f"declared remote artifact exceeds the {max_bytes}-byte limit: {rel}"
                    )
                out.write(chunk)
        os.replace(tmp, dest)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _extract_tar_into_workspace(
    fileobj: Any, workspace: Path, allowed: set[str], max_bytes: int,
) -> list[str]:
    """Validate and extract a tar stream into *workspace*; regular files only."""
    fetched: list[str] = []
    try:
        archive = tarfile.open(fileobj=fileobj, mode="r|")
    except tarfile.TarError as exc:
        raise _kb.ArtifactPreservationError(f"remote artifact archive is unreadable: {exc}") from exc
    with archive:
        for member in archive:
            rel = _validated_member_rel(member.name, allowed)
            if rel is None:
                raise _kb.ArtifactPreservationError(
                    f"remote artifact archive member is outside the declared set: {member.name!r}"
                )
            if member.isdir():
                continue
            if not member.isfile():
                raise _kb.ArtifactPreservationError(
                    f"remote artifact {member.name!r} is not a regular file"
                )
            if member.size > max_bytes:
                raise _kb.ArtifactPreservationError(
                    f"declared remote artifact exceeds the {max_bytes}-byte limit: {rel}"
                )
            extracted = archive.extractfile(member)
            if extracted is None:
                raise _kb.ArtifactPreservationError(f"could not read remote artifact: {rel}")
            _store_regular_file(extracted, workspace / rel, max_bytes, rel)
            if rel not in fetched:
                fetched.append(rel)
    return fetched


def _fetch_remote_files(
    settings: dict[str, Any], remote_workspace: str, rels: list[str], local_workspace: Path,
) -> list[str]:
    """Fetch *rels* from the remote workspace with one ssh+tar stream; returns fetched rels."""
    if not settings.get("host") or not settings.get("user"):
        raise _kb.ArtifactPreservationError("ssh artifact fetch requires ssh_host and ssh_user")
    remote_cmd = (
        f"tar -cf - -C {shlex.quote(remote_workspace)} -- "
        + " ".join(shlex.quote(rel) for rel in rels)
    )
    argv = ssh_base_argv(
        host=settings["host"], user=settings["user"], port=settings["port"], key=settings["key"],
    ) + [remote_cmd]
    try:
        proc = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
        )
    except OSError as exc:
        raise _kb.ArtifactPreservationError(f"could not start ssh to fetch remote artifacts: {exc}") from exc
    try:
        fetched = _extract_tar_into_workspace(
            proc.stdout, local_workspace, set(rels), _kb.KANBAN_ATTACHMENT_MAX_BYTES,
        )
        if proc.stdout is not None:
            proc.stdout.close()
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        if proc.stderr is not None:
            proc.stderr.close()
        returncode = proc.wait(timeout=30)
    except BaseException:
        with contextlib.suppress(OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)
        raise
    if returncode != 0:
        detail = stderr_bytes.decode("utf-8", errors="replace").strip()[:300]
        raise _kb.ArtifactPreservationError(
            f"remote artifact fetch failed (exit {returncode}): {detail}"
        )
    missing = sorted(set(rels) - set(fetched))
    if missing:
        raise _kb.ArtifactPreservationError(
            f"remote artifact fetch did not return declared files: {missing}"
        )
    return fetched


def fetch_ssh_completion_artifacts(
    conn: sqlite3.Connection, task_id: str, metadata: Optional[dict],
) -> Optional[dict]:
    """Fetch declared artifacts from the mapped SSH workspace into the local shadow workspace.

    Returns *metadata* unchanged when the backend is not ssh, no remote workspace root is set,
    the task has no managed scratch workspace, or no declared artifact maps into the workspace.
    Otherwise returns a copy with declared paths rewritten to the fetched local files and
    ``metadata["ssh_workspace"] = {"remote_workspace": ..., "fetched": [...]}``. Any mapping or
    fetch failure raises ``ArtifactPreservationError`` before the completion transaction.
    """
    if not isinstance(metadata, dict):
        return metadata
    declared = metadata.get("artifacts")
    if not isinstance(declared, (list, tuple)) or not declared:
        return metadata
    settings = _ssh_artifact_settings()
    if settings is None:
        return metadata
    workspace = _kb._scratch_workspace(conn, task_id)
    if workspace is None or not _kb._is_managed_scratch_path(workspace):
        return metadata
    local_ws = posixpath.normpath(str(workspace))
    root = str(settings["remote_root"])
    if root == "/" or not root.startswith("/") or ".." in root.split("/"):
        raise _kb.ArtifactPreservationError(f"invalid ssh_remote_workspace_root {root!r}")
    from terminal_backends.config import map_ssh_remote_workspace

    remote_ws = map_ssh_remote_workspace(local_ws, remote_root=root, local_root=str(_kb.workspaces_root()))
    if remote_ws is None:
        raise _kb.ArtifactPreservationError(
            f"declared artifacts for {task_id} cannot be mapped from workspace {local_ws} under {root}"
        )
    rel_for_entry: list[Optional[str]] = []
    rels: list[str] = []
    for item in declared:
        text = item.strip() if isinstance(item, str) else ""
        if text and ".." in text.split("/"):
            raise _kb.ArtifactPreservationError(f"declared artifact path contains '..': {text}")
        rel = _relative_under(text, local_ws) if text else None
        if rel is None and text:
            rel = _relative_under(text, remote_ws)
        rel_for_entry.append(rel)
        if rel and rel not in rels:
            rels.append(rel)
    if not rels:
        return metadata
    fetched = _fetch_remote_files(settings, remote_ws, rels, Path(local_ws))
    rewritten: list[Any] = [
        str(Path(local_ws) / rel) if rel else item
        for item, rel in zip(declared, rel_for_entry)
    ]
    updated = dict(metadata)
    updated["artifacts"] = rewritten
    updated["ssh_workspace"] = {"remote_workspace": remote_ws, "fetched": fetched}
    return updated


# Late-bound origin namespace (see module docstring); imported LAST so kanban_db is fully
# populated before this module binds it.
import hermes_cli.kanban_db as _kb
