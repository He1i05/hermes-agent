"""Resolve the ``hermes`` CLI invocation for kanban worker spawns.

Split out of ``hermes_cli.kanban_db_dispatch``: pure path/PATH helpers with no dispatcher state,
so the dispatcher file keeps only the ``_resolve_hermes_argv`` entry point.  The module argv
(``sys.executable -m hermes_cli.main``) must win over a PATH lookup so an attacker-planted
``hermes`` cannot shadow the running install (#111569).
"""

from __future__ import annotations

import os
import re
import sys
from typing import Optional


def _is_windows() -> bool:
    return sys.platform == "win32"


def module_argv() -> list[str]:
    """Interpreter-bound Hermes CLI invocation (``hermes_cli.main`` is the
    console-script target — there is no top-level ``hermes`` package)."""
    return [sys.executable, "-m", "hermes_cli.main"]


def absolute_hermes_path(path: str) -> str:
    """Return an absolute filesystem path for a resolved Hermes shim."""
    expanded = os.path.expanduser(path)
    return expanded if os.path.isabs(expanded) else os.path.abspath(expanded)


def looks_like_path(value: str) -> bool:
    """Return true when a command override is an explicit path, not a name."""
    expanded = os.path.expanduser(value)
    return (
        expanded.startswith("~")
        or os.path.isabs(expanded)
        or bool(os.path.dirname(expanded))
        or "\\" in expanded
        or bool(re.match(r"^[A-Za-z]:", expanded))
    )


def is_windows_batch_shim(path: str) -> bool:
    """Return true for Windows shell/batch shims that should not be argv[0]."""
    return path.lower().endswith((".cmd", ".bat"))


def path_search_names(command: str) -> list[str]:
    """Return executable names to try for an unqualified command."""
    if not _is_windows() or os.path.splitext(command)[1]:
        return [command]
    raw = os.environ.get("PATHEXT") or ".COM;.EXE;.BAT;.CMD"
    return [command + ext for ext in raw.split(";") if ext]


def safe_which_no_cwd(command: str) -> Optional[str]:
    """Resolve a bare command from PATH without implicit current-dir search.

    On Windows ``shutil.which`` may search the current directory before PATH
    for bare names — unsafe for a dispatcher. Only explicit PATH entries are
    considered; empty / ``.`` entries are skipped.
    """
    for raw_dir in os.environ.get("PATH", "").split(os.pathsep):
        if not raw_dir or raw_dir == ".":
            continue
        directory = os.path.expanduser(raw_dir)
        for name in path_search_names(command):
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate) and (_is_windows() or os.access(candidate, os.X_OK)):
                return candidate
    return None


def hermes_path_argv(path: str) -> list[str]:
    """argv for a resolved Hermes executable path. Windows batch shims
    (``.cmd``/``.bat``) are unsafe as argv[0] because the argument vector
    includes task-derived values; prefer the module form."""
    if _is_windows() and is_windows_batch_shim(path):
        return module_argv()
    return [absolute_hermes_path(path)]


def resolve_argv() -> list[str]:
    """Resolve the ``hermes`` invocation as argv for ``Popen``: ``$HERMES_BIN``
    (path-like -> absolute; bare names keep PATH semantics, never a
    same-directory file), then the running interpreter's ``sys.executable -m
    hermes_cli.main`` (exactly this install; also covers shim-less cron,
    systemd ``User=``, launchd), then ``which("hermes")`` (Windows: safe PATH
    search, batch shims fall back to the module form) only when ``hermes_cli``
    is not importable. The module argv must win over PATH: a PATH-first lookup
    lets an attacker-planted ``hermes`` shadow the running install (#111569).
    Mirrors ``gateway.run._resolve_hermes_bin``; local because ``hermes_cli``
    sits below ``gateway`` in the dependency order.
    """
    import importlib.util
    import shutil

    env_bin = os.environ.get("HERMES_BIN", "").strip()
    if env_bin:
        if looks_like_path(env_bin):
            return hermes_path_argv(env_bin)
        resolved_env_bin = safe_which_no_cwd(env_bin)
        if resolved_env_bin:
            return hermes_path_argv(resolved_env_bin)
        return module_argv()

    try:
        spec = importlib.util.find_spec("hermes_cli")
    except (ImportError, ValueError):
        spec = None
    if spec is not None:
        return module_argv()

    hermes_bin = safe_which_no_cwd("hermes") if sys.platform == "win32" else shutil.which("hermes")
    if hermes_bin:
        return hermes_path_argv(hermes_bin)
    return module_argv()
