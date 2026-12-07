"""Task workspace lifecycle: scratch/dir/worktree resolution (incl. git worktree creation), post-completion cleanup with containment guards, worker tmux teardown and the first-use scratch-workspace tip.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import time
import unicodedata
from pathlib import Path
from typing import Any, Optional
from typing import TYPE_CHECKING
import contextlib

from hermes_cli.kanban_constants import task_path_segment
from hermes_cli.worktree_ops import (
    _cleanup_failed_worktree_add,
    release_lsp_clients,
    seed_first_commit,
)
from utils.git import run_git

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Task

_REMOVABLE_KINDS = ("scratch", "worktree")


def _path_key(path: Path | str | None) -> str:
    """Unicode-form-insensitive identity for a filesystem path.

    macOS hands back DECOMPOSED path strings (NFD: ``o`` + U+0308) for names the
    user typed in composed form (NFC: ``ö``) — a OneDrive/FileProvider path like
    ``OneDrive-Persönlich`` round-trips through ``git rev-parse --show-toplevel``
    as NFD while the DB row holds NFC. Raw ``Path`` equality then reports a real
    repo root as "not a repo" purely on Unicode form, so every path identity
    check here goes through this key.
    """
    return unicodedata.normalize("NFC", str(path)) if path is not None else ""

# Statuses after which a task no longer needs a workspace: a child stops
# needing its parent's handoff artifacts, and a sharer stops holding a dir.
_TERMINAL_STATUSES_SQL = "('done', 'archived', 'failed', 'cancelled')"

_ACTIVE_CHILDREN_SQL = (
    "SELECT 1 FROM task_links l "
    "JOIN tasks t ON t.id = l.child_id "
    f"WHERE l.parent_id = ? AND t.status NOT IN {_TERMINAL_STATUSES_SQL} "
    "LIMIT 1"
)

_WORKSPACE_ROW_SQL = "SELECT workspace_kind, workspace_path, branch_name FROM tasks WHERE id = ?"


def _git(
    repo_root: Path, *args: str, timeout: float, terminate_grace: Optional[float] = None
) -> subprocess.CompletedProcess:
    """``git -C repo_root args``; never raises on a non-zero exit.

    *terminate_grace* is for repo-mutating commands (``worktree add``): the child is then
    SIGTERMed first and SIGKILLed only after the grace, so git removes its own lock and tmp
    files instead of stranding them — the doctrine ``git_commit_graph.run_bounded_git`` states.

    :func:`noninteractive_repo_git_env` (GHSA-7x36-8jrh-v4pw): the dispatcher runs ``worktree add``
    unattended, which executes the repo's hooks, ``core.fsmonitor`` and smudge filters.
    """
    from hermes_cli._subprocess_compat import FILTER_DISCOVERY_FAILED, workspace_git
    guarded = workspace_git(repo_root, worktree_add=args[:2] == ("worktree", "add"))
    if guarded is None:
        return subprocess.CompletedProcess(["git", "-C", str(repo_root), *args], 1, "", FILTER_DISCOVERY_FAILED)
    return run_git(
        ["-C", str(repo_root), *args],
        cwd=None,
        env=guarded[1],
        timeout=timeout,
        terminate_grace=terminate_grace,
        git=guarded[0],
    )


_RUNNING_PATHS_SQL = (
    "SELECT id, status, claim_lock, claim_expires, worker_pid, worker_started_at, workspace_path "
    "FROM tasks WHERE id != ? AND status = 'running' AND workspace_path IS NOT NULL"
)
_ENDED_RUN_PATHS_SQL = (
    "SELECT t.id, t.workspace_path, r.claim_lock, r.worker_pid, r.worker_started_at "
    "FROM task_runs r JOIN tasks t ON t.id = r.task_id WHERE r.ended_at > ? "
    "AND r.worker_pid IS NOT NULL AND r.worker_started_at IS NOT NULL AND t.workspace_path IS NOT NULL"
)


def _dir_key(raw: str) -> Optional[str]:
    """Comparable identity of a stored directory; None when unusable (``~nobody/x``), which the claim
    leaves to the spawn step: it fails that card alone instead of the whole tick."""
    try:
        return _path_key(Path(raw).expanduser().resolve(strict=False))
    except (OSError, RuntimeError, ValueError):
        return None


def _worktree_runs_in(path: Path, task_id: str, branch: str) -> bool:
    """Whether :func:`_resolve_worktree_workspace` would run a ``worktree`` card in its stored path
    itself: its own checkout on a retry, a fresh ``worktree add`` there, or another branch's checkout
    with no repo around it to fall back to. A repo root anchors ``<repo>/.worktrees/<id>``."""
    if _is_linked_worktree_checkout(path):
        root = _repo_root_for_worktree_target(path.parent)
        return (root is None or _git_current_branch(path) == branch
                or _dir_key(str(root / ".worktrees" / task_id)) == _dir_key(str(path)))
    return _path_key(_git_toplevel(path)) != _path_key(path.resolve(strict=False))


def _runs_in_stored_path(own: sqlite3.Row, task_id: str) -> bool:
    return own["workspace_kind"] != "worktree" or _worktree_runs_in(
        Path(own["workspace_path"]).expanduser(), task_id, (own["branch_name"] or "").strip() or f"wt/{task_id}")


def workspace_holder(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """Id of the task whose worker is in ``task_id``'s directory, else None.

    A ``running`` row holds its directory until the board releases it: the crash sweep opens every
    dispatch tick, so a dead sibling is back in ``ready`` before the next claim. Without a sweep the
    hold still ends once the claim has expired and no live worker backs it. A run that ended (done,
    review, blocked, reclaimed; this task's own included) holds it while its worker is still exiting,
    for at most twice the reaper's grace, so a process nobody can kill never blocks it for good.
    A path-less task gets a per-id directory and never collides; git is asked only on a path match."""
    own = conn.execute(_WORKSPACE_ROW_SQL, (task_id,)).fetchone()
    if own is None or not own["workspace_path"] or (key := _dir_key(own["workspace_path"])) is None:
        return None
    now = int(time.time())
    for row in conn.execute(_RUNNING_PATHS_SQL, (task_id,)).fetchall():
        if _dir_key(row["workspace_path"]) == key and (
                (_kb._to_epoch(row["claim_expires"]) or 0) > now or _kb._claim_is_live(row)):
            return row["id"] if _runs_in_stored_path(own, task_id) else None
    for row in conn.execute(_ENDED_RUN_PATHS_SQL, (now - 2 * _kbd.TERMINAL_WORKER_REAP_GRACE_SECONDS,)).fetchall():
        if (_dir_key(row["workspace_path"]) == key and row["worker_pid"] != os.getpid()
                and str(row["claim_lock"] or "").startswith(_kb._host_prefix())
                and _kbd._worker_alive(row["worker_pid"], row["worker_started_at"])):
            return row["id"] if _runs_in_stored_path(own, task_id) else None
    return None


def stored_dir(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """Comparable identity of the directory stored on the card, None without a usable one."""
    own = conn.execute(_WORKSPACE_ROW_SQL, (task_id,)).fetchone()
    return _dir_key(own["workspace_path"]) if own is not None and own["workspace_path"] else None


def preview_busy(conn: sqlite3.Connection, task_id: str, taken: set[str]) -> bool:
    """:func:`workspace_holder` for a dry run, which claims nothing: *taken* carries the directories
    of the cards it already listed, and gains this one's when the card would start."""
    if workspace_holder(conn, task_id) is not None:
        return True
    key = stored_dir(conn, task_id)
    if key is None or not _runs_in_stored_path(conn.execute(_WORKSPACE_ROW_SQL, (task_id,)).fetchone(), task_id):
        return False
    busy = key in taken
    taken.add(key)
    return busy


def add_workspace_waits(conn: sqlite3.Connection, contexts: dict[str, dict]) -> dict[str, dict]:
    """Give each ready card that waits for its directory a ``waiting_for`` id, so diagnostics do not call it stranded."""
    for row in conn.execute("SELECT id FROM tasks WHERE status = 'ready' AND workspace_path IS NOT NULL").fetchall():
        if row["id"] in contexts and (holder := workspace_holder(conn, row["id"])) is not None:
            contexts[row["id"]]["waiting_for"] = holder
    return contexts


def refuse_busy_workspace_claim(conn: sqlite3.Connection, task_id: str) -> bool:
    """True (claim refused, card stays where it is) while another worker is in
    ``task_id``'s directory; the next tick retries. One ``claim_rejected`` event per holder,
    not one per tick. Caller holds the txn."""
    holder = workspace_holder(conn, task_id)
    if holder is None:
        return False
    payload = {"reason": "workspace_busy", "holder": holder}
    last = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY id DESC LIMIT 1", (task_id,)).fetchone()
    if last is None or last["kind"] != "claim_rejected" or last["payload"] != _kb._json_or_null(payload):
        _kb._append_event(conn, task_id, "claim_rejected", payload)
    return True


def _has_active_children(conn: sqlite3.Connection, task_id: str) -> bool:
    return conn.execute(_ACTIVE_CHILDREN_SQL, (task_id,)).fetchone() is not None


_TERMINAL_TASK_SQL = (
    f"SELECT 1 FROM tasks WHERE id = ? AND status IN {_TERMINAL_STATUSES_SQL}"
)


def _is_terminal_task(conn: sqlite3.Connection, task_id: str) -> bool:
    return conn.execute(_TERMINAL_TASK_SQL, (task_id,)).fetchone() is not None


_OTHER_LIVE_PATHS_SQL = (
    "SELECT workspace_path FROM tasks "
    "WHERE id != ? AND workspace_path IS NOT NULL "
    f"AND status NOT IN {_TERMINAL_STATUSES_SQL}"
)
# Sibling boards mint their own ids, so the id being cleaned up here can
# name a different live task there. Do not exclude it.
_ANY_LIVE_PATHS_SQL = (
    "SELECT workspace_path FROM tasks "
    "WHERE workspace_path IS NOT NULL "
    f"AND status NOT IN {_TERMINAL_STATUSES_SQL}"
)


def _conn_uses_path(
    conn: sqlite3.Connection, task_id: str, key: str, *, exclude_task_id: bool = True
) -> bool:
    if exclude_task_id:
        rows = conn.execute(_OTHER_LIVE_PATHS_SQL, (task_id,)).fetchall()
    else:
        rows = conn.execute(_ANY_LIVE_PATHS_SQL).fetchall()
    # A board's default directory can be shared by hundreds of tasks. Keep the
    # first few hundred successful resolutions for this scan only. SQL DISTINCT
    # can spill unique paths to disk before we even check the first match.
    checked: set[str] = set()
    for row in rows:
        other = row["workspace_path"]
        if not other or other in checked:
            continue
        try:
            other_key = _path_key(Path(other).expanduser().resolve(strict=False))
        except OSError:
            continue
        # Recursive cleanup also removes a live task's directory below this one.
        # Use path components so a sibling such as work-2 does not pin work.
        if Path(other_key).is_relative_to(key):
            return True
        if len(checked) < 256:
            checked.add(other)
    return False


def _sibling_board_db_files(conn: sqlite3.Connection) -> list[Path]:
    """Every other board's ``kanban.db``. Raises ``OSError`` when the set is unknown.

    ``kanban_db_path`` follows ``HERMES_KANBAN_DB`` and would collapse every
    slug onto the pinned file, so the scan uses the on-disk layout: the
    default board at ``<home>/kanban.db`` and named boards at
    ``<home>/kanban/boards/<slug>/kanban.db``.
    """
    from hermes_cli.kanban_db_connect import _main_db_file  # late: import cycle

    current_file = _main_db_file(conn)
    current = Path(current_file).resolve() if current_file else None
    candidates = [_kb.kanban_home() / "kanban.db"]
    root = _kb.boards_root()
    if root.is_dir():
        for child in root.iterdir():
            if child.is_dir():
                candidates.append(child / "kanban.db")
    found: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        if not path.is_file():
            continue
        resolved = path.resolve()
        if current is not None and resolved == current:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        found.append(resolved)
    return found


def _other_board_uses_path(db_file: Path, task_id: str, key: str) -> bool:
    uri = db_file.as_uri() + "?mode=ro"
    other = sqlite3.connect(uri, uri=True, timeout=1.0)
    try:
        other.row_factory = sqlite3.Row
        return _conn_uses_path(other, task_id, key, exclude_task_id=False)
    finally:
        other.close()


def _workspace_in_use_by_other(
    conn: sqlite3.Connection, task_id: str, path: Path | str
) -> Optional[str]:
    """Why *path* must be kept: ``"shared"``, ``"unknown"``, or None when free.

    ``gc``, completion and deferred parent cleanup used to ``rmtree`` a shared
    ``workspace_path`` as soon as one of its tasks went terminal. Compare the
    resolved paths for equality or a live descendant: a row may store
    ``~`` or a symlinked spelling.

    The connection covers one board. A ready task on a named board can point
    at the same directory. If that set of databases cannot be read, refuse
    the delete (``"unknown"``) and log the board DB that failed, so one broken
    sibling DB is not reported as a live sharer.
    """
    try:
        key = _path_key(Path(path).expanduser().resolve(strict=False))
    except OSError as exc:
        _kb._log.warning("Cannot resolve workspace %s for task %s: %s", path, task_id, exc)
        return "unknown"
    if not key:
        return None
    try:
        if _conn_uses_path(conn, task_id, key):
            return "shared"
    except sqlite3.Error as exc:
        _kb._log.warning("Cannot read live workspaces for task %s: %s", task_id, exc)
        return "unknown"
    try:
        siblings = _sibling_board_db_files(conn)
    except OSError as exc:
        _kb._log.warning("Cannot list kanban boards for task %s: %s", task_id, exc)
        return "unknown"
    for db_file in siblings:
        try:
            if _other_board_uses_path(db_file, task_id, key):
                return "shared"
        except (OSError, sqlite3.Error) as exc:
            _kb._log.warning(
                "Cannot read board db %s for task %s: %s", db_file, task_id, exc,
            )
            return "unknown"
    return None


def _defer_shared_workspace_cleanup(
    conn: sqlite3.Connection, task_id: str, path: Path | str
) -> bool:
    """Skip removal and record why, when *path* may still be used by a live task."""
    reason = _workspace_in_use_by_other(conn, task_id, path)
    if reason is None:
        return False
    if reason == "shared":
        _kb._log.warning(
            "Deferring workspace cleanup for task %s: %s is still used by "
            "another non-terminal task",
            task_id, path,
        )
    else:
        _kb._log.warning(
            "Deferring workspace cleanup for task %s: cannot tell whether "
            "another task still uses %s",
            task_id, path,
        )
    try:
        _kb._append_event(
            conn, task_id, "workspace_cleanup_deferred_shared",
            {"path": str(path), "reason": reason},
        )
    except sqlite3.Error:
        pass
    return True


def _defer_shared_worktree_cleanup(
    conn: sqlite3.Connection, task_id: str, path: Path | str
) -> bool:
    """Defer removing a linked worktree another live task may still use.

    Only a real linked worktree is ever removed, so the sharing scan runs just
    for those.
    """
    wt = Path(path).expanduser()
    return (
        wt.is_dir()
        and _is_linked_worktree_checkout(wt)
        and _defer_shared_workspace_cleanup(conn, task_id, path)
    )


def _lexical_path(path: Path | str) -> Path:
    """Absolute, ``..``-collapsed, NFC form of *path* WITHOUT following symlinks."""
    return Path(_path_key(os.path.abspath(path)))


def _managed_scratch_path_info(p: Path) -> tuple[bool, Optional[str]]:
    """Return whether *p* is managed scratch storage and the matching board.

    *p* must be strictly below a managed root both after resolving symlinks
    AND lexically (as spelled, without resolving). Resolved containment alone
    is not enough: when a root is itself a symlink to a broad directory
    (relocated storage, or a planted link), every path inside the link target
    would resolve "under" the root, so a scratch task naming such a path
    directly would get it rmtree'd. Tasks created through the root are spelled
    through it, so the lexical check keeps them managed. A root's lexical form
    is accepted both as configured and with its anchor (kanban home, or the
    override's parent) resolved, so a process spelling a symlinked home by its
    real path still matches; the managed ``kanban/.../workspaces`` components
    themselves are never resolved for the lexical check.
    """
    try:
        p_abs = p.resolve(strict=False)
    except OSError:
        return False, None
    p_lex = _lexical_path(p)
    # (resolved root, lexical spellings of the root, board)
    roots: list[tuple[Path, tuple[Path, ...], Optional[str]]] = []

    def _add_root(
        anchor: Path, anchor_real: Path, parts: tuple[str, ...], board: Optional[str]
    ) -> None:
        root = anchor.joinpath(*parts)
        with contextlib.suppress(OSError):
            roots.append((
                root.resolve(strict=False),
                (_lexical_path(root), _lexical_path(anchor_real.joinpath(*parts))),
                board,
            ))

    override = os.environ.get("HERMES_KANBAN_WORKSPACES_ROOT", "").strip()
    if override:
        override_root = Path(override).expanduser()
        with contextlib.suppress(OSError):
            override_parent = override_root.parent
            _add_root(
                override_parent,
                override_parent.resolve(strict=False),
                (override_root.name,),
                None,
            )
    try:
        home = _kb.kanban_home()
        # Resolve the shared anchor once, not once per board root.
        home_real = home.resolve(strict=False)
    except OSError:
        home = None
    if home is not None:
        _add_root(home, home_real, ("kanban", "workspaces"), _kb.DEFAULT_BOARD)
        entries: list[Path] = []
        with contextlib.suppress(OSError):
            entries = list((home / "kanban" / "boards").resolve(strict=False).iterdir())
        for entry in entries:
            with contextlib.suppress(OSError):
                if entry.is_dir():
                    _add_root(
                        home, home_real, ("kanban", "boards", entry.name, "workspaces"), entry.name
                    )
    for root, lexical_roots, board in roots:
        if p_abs == root:
            continue
        try:
            if p_abs.is_relative_to(root) and any(
                p_lex != lex and p_lex.is_relative_to(lex) for lex in lexical_roots
            ):
                return True, board
        except ValueError:
            continue
    return False, None


def _scratch_workspace(conn: sqlite3.Connection, task_id: str) -> Optional[Path]:
    """Expanded ``workspace_path`` when the task uses a scratch workspace, else ``None``."""
    row = conn.execute(
        "SELECT workspace_kind, workspace_path FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    if not row or row["workspace_kind"] != "scratch" or not row["workspace_path"]:
        return None
    return Path(row["workspace_path"]).expanduser()


def _anchor_relative_artifacts(
    conn: sqlite3.Connection, task_id: str, metadata: Optional[dict], caller_cwd: Optional[str] = None,
) -> Optional[dict]:
    """``metadata`` with relative ``artifacts`` made absolute under the task's own workspace, whatever
    directory the completing process runs in. An entry that leaves the workspace (``..``, a symlink)
    stays as declared, so staging and the notifier refuse it; URLs are not paths.

    ``caller_cwd`` is the folder the worker stands in, when the entry point knows it. Inside the
    workspace, a file that exists only relative to it is the one meant. If the workspace root holds a
    different file of that name, raise: cleanup deletes whichever one is not picked."""
    if not isinstance(metadata, dict):
        return metadata
    declared = metadata.get("artifacts")
    row = conn.execute("SELECT workspace_path FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if not isinstance(declared, (list, tuple)) or not row or not row["workspace_path"]:
        return metadata
    workspace = Path(row["workspace_path"]).expanduser()
    root = workspace.resolve()
    stands_in = Path(caller_cwd).expanduser().resolve() if caller_cwd else root
    bases = [workspace]
    if stands_in != root and stands_in.is_relative_to(root):
        bases.append(workspace / stands_in.relative_to(root))
    anchored: dict[Any, Any] = {}  # resolved file -> entry: one file listed under two names is sent once
    for item in declared:
        key: Any = str(item)
        if isinstance(item, str) and item.strip() and "://" not in item:
            path = Path(item.strip()).expanduser()
            inside = [p for p in (base / path for base in bases) if p.resolve().is_relative_to(root)]
            files = {p.resolve(): p for p in inside if p.is_file()}
            if len(files) > 1:
                raise _kb.ArtifactPreservationError(
                    f"{item!r} could be either of two files: {' or '.join(map(str, files.values()))}. "
                    "List the full path of the one you mean")
            if inside:
                chosen = next(iter(files.values()), inside[0])
                item, key = str(chosen), chosen.resolve()
        anchored.setdefault(key, item)
    return {**metadata, "artifacts": list(anchored.values())}


def _artifact_event_fields(metadata: Any, deliver_files: bool = True) -> dict[str, Any]:
    """Handoff event fields for the declared files; ``missing_artifacts`` names those that cannot be
    delivered because no such file was found, so the notifier and ``kanban show`` can say so.
    ``deliver_files=False`` (a chat member who may not name host files wrote the handoff) declares none
    and marks the event, so the notifier attaches nothing its text names either."""
    if not deliver_files:
        return {"deliver_files": False}
    declared = _kb._cleaned_artifact_paths(metadata)
    missing = [
        item for item in declared
        if "://" not in item and not (Path(item).expanduser().is_absolute() and Path(item).expanduser().is_file())
    ]
    fields = {"artifacts": declared, "missing_artifacts": missing}
    return {key: paths for key, paths in fields.items() if paths}


def _is_managed_scratch_path(p: Path) -> bool:
    """True iff *p* is a STRICT descendant of a kanban-managed ``workspaces/``
    root (``HERMES_KANBAN_WORKSPACES_ROOT``, ``<kanban_home>/kanban/workspaces``,
    or ``<kanban_home>/kanban/boards/<slug>/workspaces``). A path equal to a
    root is not managed (deleting it would wipe every task's scratch dir);
    ``<kanban_home>/kanban``, ``.../logs`` and ``.../boards/<slug>`` hold
    Hermes' own DB and metadata. :func:`_cleanup_workspace` refuses
    ``rmtree`` outside managed storage — a board ``default_workdir`` on a real
    source tree paired with ``workspace_kind='scratch'`` would otherwise make
    task completion delete user data.

    See #28818.
    """
    return _managed_scratch_path_info(p)[0]


def _cleanup_workspace(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """Remove a task's scratch workspace dir and kill its stale tmux session.

    Called from :func:`complete_task` after the transaction commits; best-effort
    so cleanup never blocks completion. ``scratch`` is removed; ``worktree``
    only when provably free of work (clean tree, every commit reachable from a
    remote-tracking ref); ``dir`` is intentionally preserved.

    Returns the path ACTUALLY removed (``None`` when nothing was). Callers that
    must report the loss — ``abandon_task``'s ``reaped_workspace`` — need the
    outcome, not the intention: a deferred worktree and a refused out-of-scratch
    path both leave the evidence in place.
    """
    try:
        row = conn.execute(_WORKSPACE_ROW_SQL, (task_id,)).fetchone()
        if not row:
            return None
        kind: Optional[str] = row["workspace_kind"]
        path: Optional[str] = row["workspace_path"]
        if kind not in _REMOVABLE_KINDS or not path:
            # Not removable itself, but completing may still unblock a deferred
            # parent scratch cleanup (e.g. a 'dir' child of a scratch parent).
            # See #33774.
            _try_cleanup_parent_workspaces(conn, task_id)
            return None
        # Defer while any child is not yet terminal so it can still read
        # handoff artifacts from this workspace.
        if _has_active_children(conn, task_id):
            _kb._log.debug(
                "Deferring %s workspace cleanup for task %s: "
                "active children still need workspace at %s",
                kind, task_id, path,
            )
            return None
        # Kill the (dead) tmux worker session BEFORE removing a worktree so a
        # lingering worker never has its cwd deleted from under it.
        if kind == "worktree":
            _cleanup_worker_tmux(conn, task_id)
            reaped = None
            if not _defer_shared_worktree_cleanup(conn, task_id, path):
                reaped = _cleanup_worktree_workspace(task_id, path, row["branch_name"])
            _try_cleanup_parent_workspaces(conn, task_id)
            return reaped
        wp = Path(path)
        reaped_scratch = None
        if wp.is_dir():
            # Containment guard: a board's ``default_workdir`` can pair
            # ``workspace_kind='scratch'`` with a user path pointing at a real
            # source tree; without this, completion would rmtree the user's data.
            # See #28818. Containment runs first so an unmanaged dir that is
            # never removed does not pay for (or log) the shared-use scan.
            if _is_managed_scratch_path(wp):
                if not _defer_shared_workspace_cleanup(conn, task_id, path):
                    release_lsp_clients(str(wp))
                    shutil.rmtree(wp, ignore_errors=True)
                    _kb._log.debug("Removed scratch workspace: %s", wp)
                    reaped_scratch = str(wp)
            else:
                _kb._log.warning(
                    "Refusing to remove out-of-scratch workspace for task %s: %s "
                    "(workspace_kind='scratch' but path is outside any "
                    "kanban-managed workspaces root)",
                    task_id, wp,
                )
        # Kill the owning worker's tmux session if it is now dead, then let any
        # parent whose children are all done run its deferred cleanup.
        _cleanup_worker_tmux(conn, task_id)
        # After cleaning up this task's workspace, check if any parent tasks now have all children done —
        # their deferred cleanup can proceed (#33774).
        _try_cleanup_parent_workspaces(conn, task_id)
        return reaped_scratch
    except Exception:
        return None  # best-effort — never block completion


def worktree_preserve_reason(path: str) -> Optional[str]:
    """Why ``_cleanup_worktree_workspace`` would PRESERVE *path* (``None`` = removable).

    Single source of truth for the worktree safety predicates, so a dry-run plan
    cannot claim it would remove a tree the real sweep keeps: clean AND every
    commit reachable from a remote-tracking ref, inside a linked worktree of a
    normal repo. Every doubt fails safe toward a reason (preserve).
    """
    try:
        from hermes_cli.worktree_ops import (
            _worktree_has_unpushed_commits,
            _worktree_is_dirty,
            removal_blocked,
        )
    except Exception:
        return "CLI safety predicates unavailable"
    try:
        wp = Path(path).expanduser()
        if not wp.is_dir():
            return "not a directory"
        common = _git_common_dir(wp)
        if common is None or common.name != ".git":
            return "not a linked worktree of a normal repo"
        repo_root = common.parent
        if _path_key(wp.resolve(strict=False)) == _path_key(repo_root.resolve(strict=False)):
            return "the main checkout"
        if _worktree_is_dirty(str(wp), str(repo_root)):
            return "dirty tree"
        if _worktree_has_unpushed_commits(str(wp)):
            return "unpushed commits"
        # Git's dirty guard ignores ignored paths: a stopped subagent's nested worktree under
        # ``.worktrees/`` (or any embedded repository) would be deleted with this tree.
        blocked = removal_blocked(str(wp))
        if blocked:
            return blocked[1]
    except Exception:
        return "safety predicates failed"
    return None


def _cleanup_worktree_workspace(
    task_id: str, path: str, branch_name: Optional[str] = None
) -> Optional[str]:
    """Remove a finished task's linked git worktree when it holds no work.

    Mirrors the CLI startup pruner (``cli._prune_stale_worktrees``): removal
    requires a clean tree AND every commit reachable from a remote-tracking
    ref; any doubt (dirty, unpushed, unresolvable repo, failing git) preserves
    it. The auto-generated ``wt/<task-id>`` branch is deleted with it; custom
    branches are kept. Best-effort; returns the removed path (``None`` when
    preserved), which is what ``abandon_task`` reports as ``reaped_workspace``.
    """
    try:
        wp = Path(path).expanduser()
        if not wp.is_dir():
            return
        reason = worktree_preserve_reason(str(wp))
        if reason is not None:
            _kb._log.info(
                "Preserving worktree for task %s: %s at %s",
                task_id, reason, wp,
            )
            return
        # Git's dirty guard ignores ignored paths: a stopped subagent's nested worktree under
        # ``.worktrees/`` (or any embedded repository) would be deleted with this tree.
        blocked = removal_blocked(str(wp))
        if blocked:
            _kb._log.info("Preserving worktree for task %s at %s: %s", task_id, wp, blocked[1])
            return
        repo_root = _git_common_dir(wp).parent
        # Windows cannot delete a directory while this process has its current
        # directory inside it. Completed workers normally run from their own
        # linked worktree, so move this process back to the main checkout
        # before asking Git to remove the worktree.
        worktree_path = wp.resolve(strict=False)
        try:
            cwd = Path.cwd().resolve(strict=False)
        except OSError:
            # cwd was already deleted (a scratch-kind child's own workspace is
            # rmtree'd before this deferred parent cleanup runs, #33774). A
            # dead cwd cannot hold the worktree open, so leaving it is safe.
            cwd = None
        if cwd is None or cwd == worktree_path or cwd.is_relative_to(worktree_path):
            try:
                os.chdir(repo_root)
            except OSError as exc:
                _kb._log.warning(
                    "Preserving worktree for task %s: cannot leave %s for %s: %s",
                    task_id, cwd or "<deleted cwd>", repo_root, exc,
                )
                return
        # No --force: git's own dirty guard re-verifies at removal time, so if
        # the tree became dirty since our check (TOCTOU) removal fails safe.
        release_lsp_clients(str(worktree_path))
        result = _git(repo_root, "worktree", "remove", str(wp), timeout=60)
        if result.returncode != 0:
            # Windows can retain a directory handle briefly after cwd changes.
            # Retry once without --force; Git still enforces its dirty guard.
            time.sleep(0.1)
            result = _git(repo_root, "worktree", "remove", str(wp), timeout=60)
        if result.returncode != 0:
            _kb._log.warning(
                "git worktree remove failed for task %s at %s: %s",
                task_id, wp, (result.stderr or result.stdout or "").strip(),
            )
            return
        _kb._log.debug("Removed worktree workspace: %s", wp)
        branch = (branch_name or "").strip() or f"wt/{task_id}"
        if branch.startswith("wt/"):
            _git(repo_root, "branch", "-D", branch, timeout=30)
        return str(wp)
    except Exception:
        return None  # best-effort — never block completion


def _try_cleanup_parent_workspaces(conn: sqlite3.Connection, task_id: str) -> None:
    """Run the deferred cleanup of any parent scratch/worktree workspace whose
    children are now all done/archived/failed/cancelled (called after each
    child completes).

    See #33774.
    """
    try:
        parents = conn.execute(
            "SELECT parent_id FROM task_links WHERE child_id = ?",
            (task_id,),
        ).fetchall()
        for (parent_id,) in parents:
            row = conn.execute(_WORKSPACE_ROW_SQL, (parent_id,)).fetchone()
            if (
                not row
                or row["workspace_kind"] not in _REMOVABLE_KINDS
                or not row["workspace_path"]
                or not _is_terminal_task(conn, parent_id)
                or _has_active_children(conn, parent_id)
            ):
                continue
            ws_path = row["workspace_path"]
            if row["workspace_kind"] == "worktree":
                if _defer_shared_worktree_cleanup(conn, parent_id, ws_path):
                    continue
                _cleanup_worktree_workspace(parent_id, ws_path, row["branch_name"])
                continue
            wp = Path(ws_path)
            if not wp.is_dir():
                continue
            if _is_managed_scratch_path(wp):
                if _defer_shared_workspace_cleanup(conn, parent_id, ws_path):
                    continue
                release_lsp_clients(str(wp))
                shutil.rmtree(wp, ignore_errors=True)
                _kb._log.debug("Deferred cleanup: removed parent %s scratch workspace: %s", parent_id, wp)
    except Exception:
        pass  # best-effort


def _cleanup_worker_tmux(conn: sqlite3.Connection, task_id: str) -> None:
    """Kill the tmux session associated with a task's assignee, if dead."""
    try:
        row = conn.execute(
            "SELECT assignee FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        if not row or not row["assignee"]:
            return
        # Workers named swarm1-12 use tmux sessions named swarm-swarm1 etc.
        session = f"swarm-{row['assignee']}"
        out = subprocess.run(
            ["tmux", "list-panes", "-t", session, "-F", "#{pane_dead}"],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=5,
            check=False,
        )
        if out.stdout.strip() == "1":
            subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True, timeout=5, check=False)
            _kb._log.debug("Killed stale tmux session: %s", session)
    except Exception:
        pass  # best-effort — never block completion


_SCRATCH_TIP_SENTINEL_NAME = ".scratch_tip_shown"


_SCRATCH_TIP_MESSAGE = (
    "scratch workspaces are ephemeral — they're deleted when the task "
    "completes. Use --workspace worktree: (git worktree) or "
    "--workspace dir:/abs/path (existing dir) to preserve worker output."
)


def _scratch_tip_sentinel_path() -> Path:
    """Path to the per-install scratch-workspace-tip sentinel file."""
    return _kb.kanban_home() / _SCRATCH_TIP_SENTINEL_NAME


def _scratch_tip_shown() -> bool:
    """True iff the scratch-workspace tip was already emitted on this install.
    Best-effort — any error re-emits, the safer failure mode for a help message."""
    try:
        return _scratch_tip_sentinel_path().exists()
    except OSError:
        return False


def _mark_scratch_tip_shown() -> None:
    """Touch the sentinel so future scratch workspaces stay silent. Best-effort:
    a failure means the tip may appear once more, preferable to crashing dispatch."""
    try:
        path = _scratch_tip_sentinel_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)
    except OSError:
        pass


def _maybe_emit_scratch_tip(
    conn: sqlite3.Connection,
    task_id: str,
    workspace_kind: Optional[str],
) -> None:
    """Emit the first-use scratch-workspace tip once per install, right after a
    scratch workspace is materialized. No-op for ``worktree``/``dir`` (preserved
    by design) and once the sentinel exists."""
    if (workspace_kind or "scratch") != "scratch" or _scratch_tip_shown():
        return
    try:
        _kb._log.warning("kanban: %s (task %s)", _SCRATCH_TIP_MESSAGE, task_id)
        with _kb.write_txn(conn):
            _kb._append_event(
                conn, task_id, "tip_scratch_workspace",
                {"message": _SCRATCH_TIP_MESSAGE},
            )
    except Exception:
        # Best-effort — never block the spawn loop over a help message.
        pass
    finally:
        _mark_scratch_tip_shown()


# ---------------------------------------------------------------------------
# Workspace resolution
# ---------------------------------------------------------------------------

def _git_toplevel(path: Path) -> Optional[Path]:
    """Return the git toplevel containing ``path``, or ``None`` if not in a repo."""
    out = _kb._git_out(path, "rev-parse", "--show-toplevel")
    if out is None:
        return None
    try:
        return Path(out).expanduser().resolve()
    except Exception:
        return Path(out).expanduser()


def _git_branch_exists(repo_root: Path, branch_name: str) -> Optional[bool]:
    """Whether ``refs/heads/<branch>`` exists: True, False, or ``None`` when unknowable.

    ``None`` matters for cleanup. A ``rev-parse`` that could not run answers nothing about the
    branch (the filter-discovery sentinel, a locked or broken repo), and the sweep deletes a
    branch only when this call is known to have created it — an inconclusive probe must never be
    read as "absent" and turn a pre-existing branch that carries work into a deletion.
    """
    try:
        result = _git(
            repo_root, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch_name}", timeout=30
        )
    except Exception:
        return None
    if result.returncode == 0:
        return True
    # ``rev-parse --verify --quiet`` exits 1 and prints nothing for a genuinely absent ref.
    if result.returncode == 1 and not (result.stderr or "").strip():
        return False
    return None


def _git_abs_path(path: Path, flag: str) -> Optional[Path]:
    out = _kb._git_out(path, "rev-parse", "--path-format=absolute", flag)
    return Path(out).expanduser().resolve(strict=False) if out else None


def _git_common_dir(path: Path) -> Optional[Path]:
    return _git_abs_path(path, "--git-common-dir")


def _git_current_branch(path: Path) -> Optional[str]:
    return _kb._git_out(path, "branch", "--show-current")


def _is_linked_worktree_checkout(path: Path) -> bool:
    """True when *path* is a linked worktree (git-dir differs from common-dir).

    One ``rev-parse`` call answers both directories.
    """
    out = _kb._git_out(
        path, "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"
    )
    lines = out.splitlines() if out else []
    return len(lines) == 2 and (
        Path(lines[0]).resolve(strict=False) != Path(lines[1]).resolve(strict=False)
    )


def _nearest_existing_path(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _repo_root_for_worktree_target(path: Path) -> Optional[Path]:
    """The repo owning a worktree under *path*: the nearest ancestor, as written, that is a
    repo root. Read lexically so a symlinked ``.worktrees`` (worktrees kept on another volume)
    never moves the anchor to wherever the link points; the resolved walk is kept for a path
    that reaches its repo only through a link (``~/wt -> <repo>/.worktrees``)."""
    for candidate in (path, *path.parents):
        if candidate.is_symlink() or not (candidate / ".git").exists():
            continue
        root = _git_toplevel(candidate)
        if root is not None and _path_key(root) == _path_key(candidate.resolve(strict=False)):
            return root
    current = _nearest_existing_path(path).resolve(strict=False)
    while True:
        repo_root = _git_toplevel(current)
        if repo_root is not None:
            return repo_root
        if current == current.parent:
            return None
        current = current.parent


# ``git worktree add`` materializes a full checkout. hermes-agent tracks ~28.4k files: one add
# measured 46s on an idle Pi 4 and exceeds 60s under normal multi-agent load, where the old
# hardcoded 60s killed the checkout mid-write (``spawn_failed``) and left a poisoned tree.
_WORKTREE_ADD_TIMEOUT = 240


def _worktree_add_locked_initializing(target: Path) -> bool:
    """True when *target*'s admin entry is still locked by an unfinished ``worktree add``.

    ``git worktree add`` locks ``.git/worktrees/<name>/locked`` with ``initializing`` for the
    whole checkout and only drops the lock on a clean exit. A killed or timed-out add leaves it
    behind next to a partial working tree and a half-written index, so such a tree must never be
    reported as ready.
    """
    admin = _git_abs_path(target, "--git-dir")
    if admin is None:
        return False
    try:
        reason = (admin / "locked").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    first = reason.strip().splitlines()[:1]
    return bool(first) and first[0].strip() == "initializing"


def _removable_worktree_leftover(repo_root: Path, target: Path) -> bool:
    """True when *target* may be deleted as the leftover of THIS repo's failed ``worktree add``.

    A caller-named ``workspace_path`` can already hold real files, in which case ``worktree add``
    fails without having written anything; clean-up must not delete what it did not create. Only
    a path that is absent, empty, or a checkout of *repo_root*'s own common dir qualifies.
    """
    if not target.exists():
        return True
    repo_common = _git_common_dir(repo_root)
    target_common = _git_common_dir(target)
    if (
        repo_common is not None
        and target_common is not None
        and _path_key(target_common) == _path_key(repo_common)
    ):
        return True
    try:
        return next(target.iterdir(), None) is None
    except OSError:
        return False


def _sweep_partial_worktree_add(
    repo_root: Path, target: Path, branch_name: str, *, delete_branch: bool
) -> None:
    """Fail-soft removal of the leftovers of a failed ``git worktree add`` (mirrors ``hermes -w``).

    *delete_branch* is False whenever the branch could predate this call: cleanup must never
    delete a pre-existing branch that may carry work. *target* itself is only removed when it is
    this repo's own half-written checkout (see :func:`_removable_worktree_leftover`).

    A killed add also strands its admin write lock (``<admin>/index.lock``): no git process will
    ever commit it, ``worktree prune`` does not remove it, and the next ``git add`` in that tree
    fails on it. The tree that owns it is being destroyed here, so it goes too.

    Only an admin entry that is this repo's OWN linked-worktree entry may lose its lock: a leftover
    dir with no admin entry of its own resolves ``--git-dir`` to the PARENT repo's ``.git`` (git
    walks up), and unlinking ``<repo>/.git/index.lock`` would drop a lock another process holds.
    """
    admin = _git_abs_path(target, "--git-dir")  # before cleanup: sweep may drop the admin entry
    common = _git_common_dir(repo_root)
    _cleanup_failed_worktree_add(
        str(repo_root),
        target,
        branch_name,
        delete_branch=delete_branch,
        remove_dir=_removable_worktree_leftover(repo_root, target),
    )
    if (
        admin is not None
        and common is not None
        and _path_key(admin.parent) == _path_key(common / "worktrees")
    ):
        with contextlib.suppress(OSError):
            (admin / "index.lock").unlink()


# ``git worktree add`` materializes a full checkout: hermes-agent tracks ~28.4k files, so one add
# is minutes of disk on a Pi under load. SIGTERM-first (see ``_git``) lets a timed-out add remove
# its own lock; the grace is the time git then gets before the SIGKILL.
_WORKTREE_ADD_KILL_GRACE = 15.0

# One ``worktree add`` at a time per REPOSITORY, across processes. The dispatcher's own lane loop
# is sequential, but the systemd gateway, every per-profile dispatcher and the transient worker
# gateways all target the same clone; unbothered they start several multi-hundred-MB checkouts in
# the same second, each starving the others into the timeout that poisons trees.
_WORKTREE_ADD_SLOT = "kanban-worktree-add.lock"
_WORKTREE_ADD_SLOT_WAIT = 300.0
_WORKTREE_ADD_SLOT_POLL_MIN = 0.25
_WORKTREE_ADD_SLOT_POLL_MAX = 2.0

# Reasons a tree may be rebuilt rather than merely refused. A missing/empty index on this repo's
# own checkout is the poisoned-add signature; anything else (an unreadable HEAD, a git failure) is
# reported without destroying a tree that may be someone's work.
_REBUILDABLE_WORKTREE_REASONS = frozenset({"index-missing", "index-empty", "locked-initializing"})


def _stamp_slot_owner(fd: int) -> None:
    """Record this pid in the slot file; best-effort, diagnostics only."""
    with contextlib.suppress(OSError):
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{os.getpid()}\n".encode())


@contextlib.contextmanager
def _worktree_add_slot(repo_root: Path):
    """Hold the repository's worktree-add slot for the body of the ``with``.

    The slot file lives in the git COMMON dir (never the deploy checkout's index) and is never
    unlinked — a waiter on a deleted inode would claim a slot nobody else can see. The kernel
    drops a dead holder's lock, so a SIGKILLed add frees the slot immediately; a holder that is
    alive but wedged costs at most ``_WORKTREE_ADD_SLOT_WAIT`` then raises (the existing
    ``spawn_failed`` path), with no partial tree because nothing was started.

    Fails open when the slot file cannot be opened at all (a read-only or exotic repo):
    serializing is an ordering aid, not a source of truth, and refusing every worktree there
    would turn a degraded host into a wedged board.
    """
    from hermes_cli.git_commit_graph import _locked_slot

    common = _git_common_dir(repo_root)
    if common is None:
        yield
        return
    slot = common / _WORKTREE_ADD_SLOT
    deadline = time.monotonic() + _WORKTREE_ADD_SLOT_WAIT
    delay = _WORKTREE_ADD_SLOT_POLL_MIN
    while True:
        stack = contextlib.ExitStack()
        try:
            fd = stack.enter_context(_locked_slot(slot, wait=False))
        except OSError as exc:
            stack.close()
            _kb._log.warning(
                "kanban: cannot open worktree-add slot %s (%s); creating worktree unserialized",
                slot, exc,
            )
            yield
            return
        if fd is not None:
            try:
                _stamp_slot_owner(fd)
                yield
            finally:
                stack.close()
            return
        stack.close()
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"kanban worktree-add slot busy for {int(_WORKTREE_ADD_SLOT_WAIT)}s: {slot}"
            )
        time.sleep(delay)
        delay = min(delay * 2, _WORKTREE_ADD_SLOT_POLL_MAX)


def _worktree_checkout_ready(
    target: Path, *, repo_root: Optional[Path] = None, freshly_created: bool = False
) -> Optional[str]:
    """``None`` when *target* is safe to hand to a worker, else a named reason.

    The admin ``locked`` file alone is not a sufficient signal. A tree can be unlocked and still
    index-less (a sweep that failed to remove, an add killed after it wrote the lock), and without
    an index every tracked file of HEAD reads as a STAGED DELETION (``28450 D`` on hermes-agent) —
    one ``git add -A && git commit`` from deleting the whole tree. Measured: rejecting a poisoned
    tree costs ~10 ms, accepting a healthy one ~0.1 s, against a multi-minute add.

    *freshly_created* adds the two checks only a just-added tree can pass: its index covers
    exactly HEAD's tracked files and the working tree matches it.
    """
    admin = _git_abs_path(target, "--git-dir")
    if admin is None:
        return "no-admin-dir"
    if _worktree_add_locked_initializing(target):
        return "locked-initializing"
    try:
        if (admin / "index").stat().st_size <= 0:
            return "index-missing"
    except OSError:
        return "index-missing"
    try:
        head = _git(target, "rev-parse", "--verify", "HEAD", timeout=30)
        if head.returncode != 0 or not (head.stdout or "").strip():
            return "head-unreadable"
        listed = _git(target, "ls-files", timeout=120)
        if listed.returncode != 0:
            return "index-unreadable"
        tracked = sum(1 for line in (listed.stdout or "").splitlines() if line.strip())
        if tracked == 0:
            return "index-empty"
        if not freshly_created:
            return None
        if repo_root is not None:
            expected = _git(repo_root, "ls-tree", "-r", "HEAD", "--name-only", timeout=120)
            if expected.returncode == 0:
                want = sum(1 for line in (expected.stdout or "").splitlines() if line.strip())
                if want != tracked:
                    return f"index-incomplete tracked={tracked} expected={want}"
        diff = _git(target, "diff-index", "--quiet", "HEAD", "--", timeout=120)
        if diff.returncode != 0:
            return "checkout-dirty"
    except (OSError, subprocess.SubprocessError):
        # A probe that could not run answers nothing: fail closed rather than hand out the tree.
        return "probe-failed"
    return None


def _worktree_reusable(repo_root: Path, target: Path) -> bool:
    """True when *target* already holds a checkout of *repo_root* that is ready for a worker."""
    if not target.exists():
        return False
    repo_common = _git_common_dir(repo_root)
    if repo_common is None or _path_key(_git_common_dir(target)) != _path_key(repo_common):
        return False
    return _worktree_checkout_ready(target) is None


def _main_repo_root(path: Path) -> Optional[Path]:
    """The repository a linked worktree belongs to (``<common>/..``), or ``None``."""
    common = _git_common_dir(path)
    if common is None or common.name != ".git":
        return None
    return common.parent


def _materialize_worktree(repo_root: Path, target: Path, branch_name: str) -> None:
    """One ``git worktree add`` at *target*, sweeping its leftovers on any failure.

    Must be called while holding :func:`_worktree_add_slot`: it removes a leftover tree of this
    repository at *target* before adding, which is only safe when no other add is in flight.
    """
    if _removable_worktree_leftover(repo_root, target) and target.exists():
        # An interrupted prior add (or a later failure) left this repo's own half-written
        # checkout behind: unlock, remove, prune before trying again at the same path. The branch
        # may predate the add, so it is kept and simply checked out again below.
        _sweep_partial_worktree_add(repo_root, target, branch_name, delete_branch=False)
    # A parent redirected into another checkout (``.worktrees`` linked into a second repo) would
    # plant this worktree inside that repo; a link to storage outside any repo is fine (#67609).
    owner = _git_toplevel(_nearest_existing_path(target.parent))
    if owner is not None and _path_key(owner) != _path_key(repo_root):
        raise ValueError(
            f"worktree target {target} lands in a different git repo ({owner}) than {repo_root}: "
            "its parent is redirected there (a symlinked .worktrees?). Point it at a folder "
            "outside any git repo, or inside this one."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    existed = _git_branch_exists(repo_root, branch_name)
    # Only a definite False proves THIS call creates the branch, and only then may the sweep
    # delete it: a pre-existing branch can carry work. An inconclusive probe (``None``) still
    # takes the ``-b`` path — it fails loudly instead of reusing a branch it cannot see.
    created_branch = existed is False
    if existed:
        argv = ["worktree", "add", str(target), branch_name]
    else:
        if seed_first_commit(repo_root):
            _kb._log.warning("%s had no commits: added an empty first one; its files are not committed, so the "
                             "worktree starts without them", repo_root)
        argv = ["worktree", "add", "-b", branch_name, str(target), "HEAD"]
    # One add is one checkout, and git's default here is SEQUENTIAL (``checkout.workers`` unset):
    # 46 s measured on an idle Pi 4, minutes under load. Two workers halve the wall clock without
    # multiplying across the board — adds are serialized per repo above, so this is the only
    # checkout running. Older git ignores unknown ``-c`` keys.
    argv = ["-c", "checkout.workers=2", "-c", "checkout.thresholdForParallelism=100", *argv]
    try:
        result = _git(
            repo_root, *argv, timeout=_WORKTREE_ADD_TIMEOUT,
            terminate_grace=_WORKTREE_ADD_KILL_GRACE,
        )
    except Exception:
        # Timed out / git unusable: the checkout is already half-written, so sweep it before the
        # dispatcher records ``spawn_failed`` — otherwise the retry inherits the poisoned tree.
        _sweep_partial_worktree_add(repo_root, target, branch_name, delete_branch=created_branch)
        raise
    if result.returncode != 0:
        stderr = (result.stderr or result.stdout or "").strip()
        _sweep_partial_worktree_add(repo_root, target, branch_name, delete_branch=created_branch)
        raise RuntimeError(
            f"git worktree add failed for {target} on branch {branch_name}: {stderr}"
        )


def _ensure_git_worktree(repo_root: Path, target: Path, branch_name: str) -> None:
    """Materialize ``target`` as a linked git worktree under ``repo_root``.

    Creation is serialized per repository and its RESULT is validated: an add that exits 0 but
    leaves a tree without a usable index (an OS-level truncation, a killed sibling write) is
    swept and rebuilt once, and if it is still unready the caller gets an exception — never a
    checkout that reads as a 28 450-file deletion.
    """
    target = target.expanduser()
    if _worktree_reusable(repo_root, target):
        return
    with _worktree_add_slot(repo_root):
        # Another process may have finished this very add while we waited for the slot.
        if _worktree_reusable(repo_root, target):
            return
        failure: Optional[str] = None
        for _attempt in range(2):
            _materialize_worktree(repo_root, target, branch_name)
            failure = _worktree_checkout_ready(
                target, repo_root=repo_root, freshly_created=True
            )
            if failure is None:
                return
            _kb._log.warning(
                "kanban: worktree %s is not checkout-ready after `git worktree add` (%s); rebuilding",
                target, failure,
            )
            _sweep_partial_worktree_add(repo_root, target, branch_name, delete_branch=False)
    raise RuntimeError(
        f"git worktree add left an unready checkout at {target} on branch {branch_name}: {failure}"
    )



def _anchored_worktree(repo_root: Path, task_id: str, branch_name: str) -> tuple[Path, str]:
    """Materialize the canonical ``<repo>/.worktrees/<task-id>`` worktree."""
    target = repo_root / ".worktrees" / task_path_segment(task_id)
    _ensure_git_worktree(repo_root, target, branch_name)
    return target, branch_name


def _resolve_worktree_workspace_ungated(task: Task, *, board: Optional[str] = None) -> tuple[Path, str]:
    """Resolve + materialize a linked git worktree for ``task``. With no
    ``task.workspace_path`` the anchor is the board's ``default_workdir`` so
    every worktree lands under a board-owned repo (``<repo>/.worktrees/<id>``)
    instead of the dispatcher's incidental CWD (whatever dir the gateway was
    launched from); with no anchor configured we fail loudly rather than guess."""
    branch_name = (task.branch_name or "").strip() or f"wt/{task.id}"
    if not task.workspace_path:
        board_slug = board if board else _kb.get_current_board()
        board_default = (_kb.read_board_metadata(board_slug).get("default_workdir") or "").strip()
        if not board_default:
            raise ValueError(
                f"task {task.id} has workspace_kind=worktree but no workspace_path, "
                f"and board {board_slug!r} has no default_workdir set. Set a board "
                "default workdir (a git repo) or create the task with "
                "--workspace worktree:<absolute-repo-path>."
            )
        anchor = Path(board_default).expanduser()
        if not anchor.is_absolute():
            raise ValueError(
                f"board {board_slug!r} default_workdir {board_default!r} is not "
                "absolute; use an absolute path to a git repo"
            )
        repo_root = _git_toplevel(anchor)
        if repo_root is None:
            raise ValueError(
                f"task {task.id} has workspace_kind=worktree but board "
                f"{board_slug!r} default_workdir {board_default!r} is not inside a git repo"
            )
        return _anchored_worktree(repo_root, task.id, branch_name)

    requested = Path(task.workspace_path).expanduser()
    if not requested.is_absolute():
        raise ValueError(
            f"task {task.id} has non-absolute worktree path "
            f"{task.workspace_path!r}; use an absolute path"
        )
    requested_resolved = requested.resolve(strict=False)

    if requested.exists() and _is_linked_worktree_checkout(requested):
        if _worktree_add_locked_initializing(requested):
            # Same poisoned leftovers at a caller-named path: an interrupted ``worktree add``
            # locked the admin entry ``initializing``. Sweep it (keeping the branch, which may
            # predate the add) and fall through to rebuild the checkout at this path.
            anchor = _repo_root_for_worktree_target(requested.parent)
            if anchor is None:
                raise RuntimeError(
                    f"task {task.id} worktree path {task.workspace_path!r} was left "
                    "half-initialized by an interrupted `git worktree add` and is not inside a "
                    "git repo to rebuild from"
                )
            _sweep_partial_worktree_add(anchor, requested, branch_name, delete_branch=False)
        else:
            actual_branch = _git_current_branch(requested)
            # Hand back the path as written: a symlinked ``.worktrees`` must not swap the card's
            # ``<repo>/.worktrees/<id>`` for its link target (dispatch persists what we return).
            if actual_branch == branch_name:
                return requested, actual_branch
            # The requested path is an existing checkout of a DIFFERENT task's
            # branch (decompose children inherit the root's workspace_path
            # verbatim, so siblings all point here). Reusing it would run this task
            # on the other task's branch — silent cross-task provenance corruption,
            # unsafe under concurrency — so fall back to our own worktree.
            fallback_root = _repo_root_for_worktree_target(requested.parent)
            if fallback_root is not None:
                fallback = fallback_root / ".worktrees" / task_path_segment(task.id)
                if _path_key(fallback.resolve(strict=False)) != _path_key(requested_resolved):
                    _ensure_git_worktree(fallback_root, fallback, branch_name)
                    return fallback, branch_name
            # No repo to anchor a fallback on (or the occupied path IS this task's
            # own canonical worktree): keep the legacy reuse rather than fail dispatch.
            return requested, actual_branch or branch_name

    repo_root = _git_toplevel(requested)
    if repo_root is not None and _path_key(requested_resolved) == _path_key(repo_root):
        return _anchored_worktree(repo_root, task.id, branch_name)

    repo_root = _repo_root_for_worktree_target(requested.parent)
    if repo_root is None:
        raise ValueError(
            f"task {task.id} worktree path {task.workspace_path!r} is not inside a git repo "
            "and does not point at a git repo root"
        )
    _ensure_git_worktree(repo_root, requested, branch_name)
    return requested, branch_name


def _resolve_worktree_workspace(task: Task, *, board: Optional[str] = None) -> tuple[Path, str]:
    """Resolve + materialize a worktree, and refuse to hand out an unready one.

    The single choke point for the five hand-off returns in
    :func:`_resolve_worktree_workspace_ungated` (anchored add, caller-named reuse, fallback add,
    legacy reuse). A checkout without a usable index reports every tracked file of HEAD as a
    staged deletion — a worker must never receive one, however it came to exist. A poisoned tree
    of this repo is swept and rebuilt once (its branch may carry work, so it is kept); anything
    else fails closed to the dispatcher's ``spawn_failed`` path.
    """
    path, branch = _resolve_worktree_workspace_ungated(task, board=board)
    reason = _worktree_checkout_ready(path)
    if reason is None:
        return path, branch
    if reason in _REBUILDABLE_WORKTREE_REASONS:
        anchor = _main_repo_root(path)
        if anchor is not None:
            _kb._log.warning(
                "kanban: worktree %s for task %s is not checkout-ready (%s); rebuilding",
                path, task.id, reason,
            )
            _ensure_git_worktree(anchor, path, branch)
            reason = _worktree_checkout_ready(path)
            if reason is None:
                return path, branch
    raise RuntimeError(
        f"task {task.id} worktree {path} is not checkout-ready ({reason})"
    )


def resolve_workspace(task: Task, *, board: Optional[str] = None) -> Path:
    """Resolve (and create if needed) the workspace for a task.

    ``scratch``: ``<board-root>/workspaces/<id>/`` — path-stable across the
    dispatcher and every profile worker. ``dir``: ``workspace_path``, created
    if missing; MUST be absolute (relative paths would resolve against the
    dispatcher's CWD — confused-deputy traversal). ``worktree``: a linked git
    worktree; a repo-root ``workspace_path`` anchors ``<repo>/.worktrees/<id>``,
    a concrete path is created/reused, none -> the board's ``default_workdir``
    (raises if unset rather than guessing). Persist via ``set_workspace_path``.
    """
    kind = task.workspace_kind or "scratch"
    if kind == "worktree":
        return _resolve_worktree_workspace(task, board=board)[0]
    if kind == "scratch" and not task.workspace_path:
        p = _kb.workspaces_root(board=board) / task_path_segment(task.id)
    elif kind == "scratch":
        # Legacy explicit-path scratch tasks get the same absolute-path guard
        # as dir: — same threat model.
        p = Path(task.workspace_path).expanduser()
        if not p.is_absolute():
            raise ValueError(
                f"task {task.id} has non-absolute workspace_path "
                f"{task.workspace_path!r}; workspace paths must be absolute"
            )
    elif kind == "dir":
        if not task.workspace_path:
            raise ValueError(f"task {task.id} has workspace_kind=dir but no workspace_path")
        p = Path(task.workspace_path).expanduser()
        if not p.is_absolute():
            raise ValueError(
                f"task {task.id} has non-absolute workspace_path "
                f"{task.workspace_path!r}; use an absolute path "
                f"(relative paths are ambiguous against the dispatcher's CWD)"
            )
    else:
        raise ValueError(f"unknown workspace_kind: {kind}")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _set_task_column(conn: sqlite3.Connection, task_id: str, column: str, value: str) -> None:
    with _kb.write_txn(conn):
        conn.execute(f"UPDATE tasks SET {column} = ? WHERE id = ?", (value, task_id))


def set_workspace_path(conn: sqlite3.Connection, task_id: str, path: Path | str) -> None:
    _set_task_column(conn, task_id, "workspace_path", str(path))


def set_branch_name(conn: sqlite3.Connection, task_id: str, branch_name: str) -> None:
    _set_task_column(conn, task_id, "branch_name", str(branch_name))


# Late-bound origin namespace (see module docstring); imported LAST so this
# module is fully populated before ``kanban_db`` imports from it.
from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_dispatch as _kbd
