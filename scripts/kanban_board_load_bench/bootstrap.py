"""Shared bootstrap: run a hermes source tree from a scratch kanban home.

Two problems this solves for the load harness:
  * the deploy checkout's editable install is a *meta-path* finder, so it outranks
    ``sys.path`` — it must come off ``sys.meta_path`` before ``hermes_cli`` is imported,
    otherwise a harness pointed at a worktree silently imports the deploy source;
  * the live board must never be opened, so every kanban path resolver is pinned to a
    scratch copy of the DB.
"""
import os
import sys
from pathlib import Path

DEFAULT_SOURCE = Path(__file__).resolve().parents[2]


def pin_source(root: str | Path) -> Path:
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    sys.meta_path[:] = [
        f for f in sys.meta_path
        if not getattr(f, "__module__", "").startswith("__editable__")
    ]
    return root


def pin_worktree_source() -> Path:
    return pin_source(DEFAULT_SOURCE)


def pin_scratch_kanban_home(home: str) -> None:
    """Point every kanban path resolver at the scratch copy, never the live board.

    The harness has no reasonable non-temp default: ``home`` is required by every
    caller and is refused when it resolves to the production board. A "temp" home
    under ``~/.hermes`` used to collapse back to the live root, which is how probe
    cards landed on the operator's board on 2026-12-06 — so the refusal keys on the
    path, not on the caller's belief that it passed a scratch dir.
    """
    from hermes_cli.kanban_test_isolation import refuse_live_board

    scratch = Path(home).expanduser()
    refuse_live_board(scratch / "kanban.db", op="kanban_board_load_bench")
    os.environ["HERMES_HOME"] = home
    os.environ["HERMES_KANBAN_HOME"] = home
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
                "HERMES_KANBAN_WORKSPACE", "HERMES_KANBAN_WORKSPACES_ROOT"):
        os.environ.pop(var, None)
