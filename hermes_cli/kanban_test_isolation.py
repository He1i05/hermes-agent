"""Live-board test-isolation guard for the kanban DB (companion to the state.db guard).

Field evidence (2026-12-06): 31 fixture/dashboard cards landed in the operator's
``~/.hermes/kanban.db`` and the two ``stale running`` rows froze ``@builder``
dispatch for 2.5 h. Two independent writers, neither of them under
``tests/conftest.py``'s ``_kanban_write_guard``:

* a pytest file that pinned only ``HERMES_HOME`` — the dispatcher's inherited
  ``HERMES_KANBAN_DB`` pin outranks every other input in
  :func:`hermes_cli.kanban_db._board_path`;
* scratch probes whose "temp home" sat *under* ``~/.hermes`` and therefore
  collapsed back to the live root in :func:`hermes_constants._hermes_root_of`.

So the refusal has to live in the library, at the DB choke points, and key on the
**resolved** path against the root the OS account really owns — every environment
variable a probe rewrites (``HERMES_HOME``, ``HERMES_KANBAN_HOME``,
``HERMES_KANBAN_DB``, ``HOME``) is an input the guard must not trust.

Two entry points:

* :func:`assert_isolated_db_path` — pytest-context guard, called by the resolver
  and by ``connect``/``init_db``. Env (``PYTEST_*``/``HERMES_TEST_ISOLATION``/
  ``HERMES_TEST_ATTEMPT``) or pytest ancestry arms it; the escape hatches are
  ``@pytest.mark.live_system_guard_bypass`` (tests/conftest.py flips
  :func:`set_bypass`) and ``HERMES_KANBAN_GUARD_BYPASS=1`` for child processes.
* :func:`refuse_live_board` — unconditional probe-harness backstop (no pytest
  needed): a dashboard/diagnostics/bench harness that resolves a production board
  must raise instead of writing fixtures into it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable, Optional


class KanbanLiveBoardRefused(RuntimeError):
    """A test/probe context resolved the production kanban board."""


#: Env twin of :func:`set_bypass` for child processes (a module global cannot
#: cross a process boundary; ancestry keeps the guard armed there).
KANBAN_GUARD_BYPASS_ENV = "HERMES_KANBAN_GUARD_BYPASS"

#: Marker tests/conftest.py exports next to the HERMES_HOME redirect. Ours, so it
#: inherits into subprocess children that rebuild their environment.
TEST_ISOLATION_MARKER_ENV = "HERMES_TEST_ISOLATION"

#: Marker the parallel runner exports into every per-file pytest process (value:
#: that attempt's temp root), which ``tests/fixtures/child_env.py`` keeps in a child
#: env rebuilt from an allowlist. Unlike ``HERMES_TEST_ISOLATION`` it changes no
#: runtime behaviour (the tui_gateway contract checks are the reason that one is
#: not carried into children), so a detached child that lost ``PYTEST_*`` and was
#: orphaned away from every pytest ancestor still proves it is a test process.
TEST_ATTEMPT_MARKER_ENV = "HERMES_TEST_ATTEMPT"

_BYPASS = False
#: Extra production roots captured before the test sandbox rewired the
#: environment (custom HERMES_HOME / HERMES_KANBAN_HOME deployments).
_EXTRA_DENY_ROOTS: tuple[Path, ...] = ()


def set_bypass(enabled: bool = True) -> None:
    """Arm/disarm the in-process escape hatch (tests/conftest.py marker handling)."""
    global _BYPASS
    _BYPASS = bool(enabled)


def set_extra_deny_roots(roots: Iterable[str | Path]) -> None:
    """Register pre-sandbox production roots (conftest calls this per test)."""
    global _EXTRA_DENY_ROOTS
    resolved: list[Path] = []
    for root in roots:
        try:
            resolved.append(Path(root).expanduser().resolve())
        except Exception:  # health: allow BLE001 -- an unresolvable root carries no deny power
            continue
    _EXTRA_DENY_ROOTS = tuple(resolved)


def real_kanban_root() -> Optional[Path]:
    """The REAL platform-default Hermes root of the OS account.

    The home comes from the OS account (``pwd.getpwuid`` via
    :func:`hermes_constants._account_home`), never from ``HOME``/``Path.home()`` or
    ``HERMES_HOME``: a test or probe rewrites those, and a rewritten ``HOME`` is how a
    fake ``<home>/.hermes`` home would otherwise look like production. Same rule as
    ``persistence/sqlite/_state/guard._real_platform_state_root`` — with the account
    home, a test that fakes HOME still isolates and the operator's board is still
    refused.
    """
    try:
        try:
            from hermes_constants import _account_home

            home = _account_home()
        except Exception:  # health: allow BLE001 -- fall back to the env-only answer
            home = Path(os.path.expanduser("~"))
        if sys.platform == "win32":
            base = os.environ.get("LOCALAPPDATA", "").strip()
            root = Path(base) / "hermes" if base else home / "AppData" / "Local" / "hermes"
        else:
            suffix = os.environ.get("HERMES_DATA_DIR_SUFFIX", "")
            root = home / (".hermes" + suffix)
        return root.resolve()
    except Exception:  # health: allow BLE001 -- no root resolved => nothing to deny
        return None


def _deny_roots() -> list[Path]:
    roots: list[Path] = []
    real = real_kanban_root()
    if real is not None:
        roots.append(real)
    roots.extend(_EXTRA_DENY_ROOTS)
    return roots


def _env_test_context() -> bool:
    return bool(
        os.environ.get("PYTEST_CURRENT_TEST")
        or os.environ.get("PYTEST_VERSION")
        or os.environ.get(TEST_ISOLATION_MARKER_ENV)
        or os.environ.get(TEST_ATTEMPT_MARKER_ENV)
    )


_ANCESTRY: Optional[bool] = None


def _has_pytest_ancestor() -> bool:
    """An ancestor is a pytest run — the one signal a rebuilt child env keeps.

    Reuses ``persistence/sqlite/_state/guard.py`` (imported lazily and memoised)
    rather than growing a second notion of "test context".
    """
    global _ANCESTRY
    if _ANCESTRY is None:
        try:
            from persistence.sqlite._state.guard import _has_pytest_ancestor as _ancestor

            _ANCESTRY = bool(_ancestor())
        except Exception:  # health: allow BLE001 -- a missing psutil fails open
            _ANCESTRY = False
    return _ANCESTRY


def in_test_context() -> bool:
    """Test context by environment (cheap) or ancestry (memoised)."""
    return _env_test_context() or _has_pytest_ancestor()


def is_production_board_path(resolved: Path, root: Path) -> bool:
    """``<root>/kanban.db`` or ``<root>/kanban/boards/<slug>/kanban.db``.

    Deeper scratch paths (workspaces, worktrees, ``kanban/workspaces/<task>/``)
    are deliberately NOT matched: they are how hermetic probes isolate.
    """
    try:
        parts = Path(resolved).relative_to(Path(root)).parts
    except (ValueError, OSError):
        return False
    if parts == ("kanban.db",):
        return True
    return (
        len(parts) == 4
        and parts[0] == "kanban"
        and parts[1] == "boards"
        and parts[3] == "kanban.db"
    )


def _refused_message(kind: str, op: str, resolved: Path, root: Path) -> str:
    return (
        f"{kind}: {op} resolved the production kanban DB at {resolved} "
        f"(under the real Hermes root {root}); "
        f"HERMES_HOME={os.environ.get('HERMES_HOME')!r}, "
        f"HERMES_KANBAN_HOME={os.environ.get('HERMES_KANBAN_HOME')!r}, "
        f"HERMES_KANBAN_DB={os.environ.get('HERMES_KANBAN_DB')!r}. "
        "Tests and probes must target a temporary board — pin HERMES_KANBAN_HOME and "
        "HERMES_KANBAN_DB to a temp dir OUTSIDE the Hermes root (a temp dir under "
        "~/.hermes collapses back to the live root). "
        f"If this really needs the live board: @pytest.mark.live_system_guard_bypass, "
        f"or export {KANBAN_GUARD_BYPASS_ENV}=1 in that process."
    )


def assert_isolated_db_path(db_path: str | Path, *, op: str, board: Optional[str] = None) -> Path:
    """Refuse a production kanban DB when this process runs under pytest.

    Called by the resolver (:func:`hermes_cli.kanban_db.kanban_db_path`) and by
    ``kanban_db_connect.connect``/``init_db``, so an inherited
    ``HERMES_KANBAN_DB`` pin, a ``db_path=`` argument and a bare
    ``kanban_db_path()`` all hit the same refusal before any I/O.

    Returns the unresolved path the caller passed (the guard never rewrites a
    caller's path — it refuses or it stays out of the way).
    """
    path = Path(db_path).expanduser()
    del board  # reserved for a future per-board allow-list; kept in the call shape
    if _BYPASS or os.environ.get(KANBAN_GUARD_BYPASS_ENV) or not in_test_context():
        return path
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):  # health: allow BLE001 -- an unresolvable path is not a live board
        return path
    for root in _deny_roots():
        if is_production_board_path(resolved, root):
            raise KanbanLiveBoardRefused(
                _refused_message("kanban test-isolation guard", op, resolved, root)
            )
    return path


def refuse_live_board(
    db_path: str | Path,
    *,
    op: str,
    allow_live: bool = False,
    roots: Optional[Iterable[str | Path]] = None,
) -> Path:
    """Probe-harness backstop: raise when *db_path* IS a production board.

    No pytest context required — a bench/dashboard/diagnostics harness runs as a
    plain script, which is precisely the shape that leaked the fixtures. Pass
    ``allow_live=True`` only in a flow whose purpose is to operate the live board.
    ``roots`` overrides the deny roots (tests inject a temp "production" root so the
    refusal is exercised without touching the real one).
    """
    path = Path(db_path).expanduser()
    if allow_live:
        return path
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):  # health: allow BLE001 -- an unresolvable path is not a live board
        return path
    candidates = _deny_roots() if roots is None else [Path(r).expanduser() for r in roots]
    for root in candidates:
        try:
            root_resolved = Path(root).resolve()
        except (OSError, RuntimeError):  # health: allow BLE001 -- skip an unresolvable root
            continue
        if is_production_board_path(resolved, root_resolved):
            raise KanbanLiveBoardRefused(
                _refused_message("live-board guard", op, resolved, root_resolved)
            )
    return path
