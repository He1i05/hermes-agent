"""Pytest-output parsing shared by ``scripts/run_tests_parallel.py`` (and pooled batches).

Per-file pytest output is scraped (never parsed from a machine format: pytest has none) for the
counts line, the collection-error signature and an interpreter crash banner. Stdlib only, like
the rest of ``scripts/run_tests/``.
"""

from __future__ import annotations

import re

__all__ = [
    "_COLLECTION_ERROR_RE",
    "_collection_error_reason",
    "_describe_interpreter_crash",
    "_parse_pytest_summary",
]

# A file that dies while importing/collecting is interrupted by pytest with
# exit 2 and ``collected 0 items / 1 error``: it has no failed-test count, so
# it must be named as its own cause or a run reads "N passed, 0 failed".
_COLLECTION_ERROR_RE = re.compile(
    r"\d+ errors? during collection|^_+ ERROR collecting ", re.MULTILINE,
)


def _parse_pytest_summary(output: str) -> dict[str, int]:
    """Extract per-file test pass/fail/skip counts from pytest output.

    pytest prints a summary line like ``12 passed, 3 skipped, 1 failed in 2.1s``
    as the last non-empty line before the short test summary.  We scrape that
    line for the individual counts so the progress display can show test-level
    granularity instead of just file-level pass/fail.

    Returns a dict with keys ``passed``, ``failed``, ``skipped``, ``errors``,
    ``xfailed``, ``xpassed`` (only keys found in the output are present).
    """
    result: dict[str, int] = {}
    # Walk backwards from the end — the summary line is always near the tail.
    for line in reversed(output.splitlines()):
        line = line.strip()
        if not line:
            continue
        # Match "N passed", "N failed", "N skipped", "N errors", "N xfailed", "N xpassed"
        for m in re.finditer(r"(\d+)\s+(passed|failed|skipped|errors|xfailed|xpassed)", line):
            result[m.group(2)] = int(m.group(1))
        # Also match "N error" (singular — pytest uses this sometimes).
        for m in re.finditer(r"(\d+)\s+error\b", line):
            result.setdefault("errors", result.get("errors", 0) + int(m.group(1)))
        if result:
            # Found the counts line — done.
            break
        # Stop at the short test summary header (if any) — everything above
        # that is individual failure details, not the counts line.
        if line.startswith("FAILED") or line.startswith("SHORT TEST SUMMARY"):
            break
    return result


def _describe_interpreter_crash(rc: int, output: str) -> str | None:
    """Return a one-line description when the pytest subprocess died instead of exiting.

    A native fault (sqlite stepping a connection another thread closed,
    #113186) kills the interpreter mid-file: faulthandler prints ``Fatal
    Python error: Segmentation fault`` and the process dies by signal, so
    there is no summary line and every count parses to 0. Without this the
    file is reported as "no tests ran (collection/import error)" under a
    summary that says ``0 failed`` — the wrong diagnosis in both places.
    """
    fatal = next(
        (line.strip() for line in output.splitlines() if "Fatal Python error:" in line),
        None,
    )
    if fatal:
        # The faulthandler banner is appended to the progress dots of the
        # last test; keep only the banner.
        fatal = fatal[fatal.index("Fatal Python error:"):]
    if rc < 0:
        import signal as _signal

        try:
            name = _signal.Signals(-rc).name
        except ValueError:
            name = f"signal {-rc}"
        return f"{fatal} ({name})" if fatal else f"killed by {name}"
    return fatal


def _collection_error_reason(output: str) -> str:
    """The one-line cause pytest gave for a file that failed to import/collect."""
    # The traceback's last ``E`` line is whole; the short-summary ``ERROR``
    # line is cut to the terminal width and only stands in under --tb=no.
    lines = output.splitlines()
    for prefix in ("E   ", "ERROR "):
        for line in reversed(lines):
            if line.startswith(prefix):
                return line[len(prefix):].strip()
    return "(see the failure output above)"
