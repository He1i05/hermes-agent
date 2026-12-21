"""Dead-worker crash sweep: host-loss classification, clean-exit evidence and the reclaim pass.

Split out of ``hermes_cli.kanban_db_dispatch``; origin-resident helpers are reached late-bound via
``_kbd`` (and ``kanban_db`` helpers via ``_kb``) so monkeypatching ``kanban_db_dispatch.<name>`` /
``kanban_db.<name>`` keeps working. ``kanban_db_dispatch`` re-imports the public and test-referenced
names at the bottom of the module.
"""

from __future__ import annotations

import os
import re
import sqlite3
import subprocess
import time
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Optional

from hermes_cli import kanban_failure_class as _fc


# ── host-caused owner loss: classify it, and never charge it to the card ──────
#
# A worker dies "of the host" when the gateway owner misses its RPC window; it
# exits nonzero carrying one of a small, closed set of strings. Before this
# classifier the crash sweep booked that as an ordinary ``_record_task_failure``:
# ``consecutive_failures`` climbed to the card's limit, a healthy card parked, and
# — when the same fingerprint appeared 3+ times in one sweep — the "systemic"
# branch tripped it at 1 with ``sticky=True``, so a host outage parked cards
# HARDER. Measured on the deployed board before the change: 41 ``gave_up`` trips
# at failure_limit 2, every one of them host-caused.
#
# The rule (design card t_82e97446, Appendix B — the reviewed r2 body):
#   * ANCHOR — the refusal wrapper must appear in the last 200 characters. That is
#     the proof the worker died inside the gateway submit path; tightened here and
#     measured at 0 of 231 crashed runs carrying gateway vocabulary without it.
#   * LABEL — read after the FIRST wrapper of the whole output, cause-first. A
#     window-truncated label depended on where the cut fell (11 of 82 measured
#     runs) and position cannot decide it: both print orders occur in the wild.
_INFRASTRUCTURE_TAIL_CHARS = 200
_INFRASTRUCTURE_BURST_MIN = 3
_HOST_LOSS_WRAPPER = "Kanban owner refused:"
_WRAPPED_CLASSES = (  # ordered: CAUSE first, CONSEQUENCE last
    ("Gateway connection timed out", "gateway_timeout"),
    ("Gateway connection failed", "gateway_connection_failed"),
    ("Gateway protocol mismatch", "gateway_protocol_mismatch"),
    ("Gateway disconnected", "gateway_disconnected"),
    ("Kanban execution unknown; retained by owner", "execution_unknown"),
)
_HOST_LOSS_BARE_TOKENS = ("owner_unavailable",)


def _host_loss_class(worker_output: Optional[str]) -> Optional[str]:
    """Closed-vocabulary host-loss class from the worker's own dying words, or ``None``.

    Two separate decisions, deliberately not one:

    * ANCHOR — the wrapper must appear in the last ``_INFRASTRUCTURE_TAIL_CHARS``
      characters. That is the proof the worker died inside the gateway submit path.
    * LABEL — read from the text after the FIRST wrapper of the whole output, with a
      fixed cause-first priority (a named cause outranks the outcome line it produced).

    ``owner_unavailable`` is checked against the tail only: it is raised as a
    ``WorkerPersistenceError`` traceback and never carries the wrapper, but a report
    that merely *mentions* the token must not classify on its own. Absent evidence
    (no tail) yields ``None`` — the ordinary card path, never a guess.
    """
    text = worker_output or ""
    tail = text[-_INFRASTRUCTURE_TAIL_CHARS:]
    if not tail:
        return None
    if _fc.is_exhausted_admission(tail):
        return None
    for token in _HOST_LOSS_BARE_TOKENS:
        if token in tail:
            return "owner_unavailable"
    if _HOST_LOSS_WRAPPER not in tail:  # anchor gate: not a host refusal
        return None
    after = text.split(_HOST_LOSS_WRAPPER, 1)[1]
    for token, cls in _WRAPPED_CLASSES:
        if token in after:
            return cls
    if "timed out" in after:  # bare timeout, incl. "Gateway bootstrap timed out"
        return "owner_refused_timeout"
    return "owner_refused_other"



# --- Clean-exit verdict: evidence, not a bare rc=0 -------------------------------------
#
# ``_exit_code_kind`` has no cause parameter: 0 -> ``clean_exit``, full stop, and that branch
# used to book ``protocol_violation`` unconditionally. A provider quota abort exits rc=0, and a
# worker that did the work but never filed the handoff exits rc=0 with the artifacts sitting in
# its workspace. Both were booked as the same crash. The cascade below tests cause first
# (provider wall -> ``rate_limited``), then evidence (-> ``work_present``), then the violation.

# Provider-wall signatures in the run-scoped log segment (the audit's measured causes).
_PROVIDER_WALL_RE = re.compile(
    r"HTTP 429|session usage limit|out of credits|Non-retryable client error", re.IGNORECASE
)

# The submitter prints ``Session: <id>`` to stderr at claim
# (``kanban_worker_client._submit_claim``), the audit's own join key; the CLI's exit summary
# prints the same label with an aligned column (``Session:        <id>``). A generous tail keeps
# a whole run block inside the window while staying bounded.
_CLAIM_SESSION_RE = re.compile(r"^Session: \S+[ \t]*$", re.MULTILINE)
_SUMMARY_SESSION_RE = re.compile(r"^Session:[ \t]{2,}\S+[ \t]*$", re.MULTILINE)
_RUN_SEGMENT_TAIL_BYTES = 200_000
# Tail used for the worker-output diagnostic when the log carries no attributable run block.
_WORKER_OUTPUT_TAIL_BYTES = 8000

# Bounded artifact probe. Scratch workspaces are small by construction, so the caps are a
# safety net, not the mechanism; the probe runs OUTSIDE the board write transaction.
_EVIDENCE_MAX_ENTRIES = 5000
_EVIDENCE_MAX_SECONDS = 0.25
_EVIDENCE_MAX_DEPTH = 6
_EVIDENCE_LIMIT = 5
_EVIDENCE_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__"})
_GIT_PROBE_TIMEOUT_SECONDS = 3


def _run_scoped_log_segment(log_text: Optional[str]) -> Optional[str]:
    """Log text belonging to this run; None when the log cannot be attributed to it.

    Two shapes exist, both in the audit's population:

    * a managed submitter prints ``Session: <id>`` at claim
      (``kanban_worker_client._submit_claim``), so the run body follows the **last** such
      marker (the CLI's exit summary, ``Session:        <id>`` with an aligned column, is not
      a claim marker and comes after it);
    * a one-shot worker prints only the exit summary, so consecutive runs in one append-mode
      log are separated by those summary lines and this run's body is what sits between the
      last two of them (the whole log when there is only one).

    None is fail-closed: an owner that refused before submitting leaves no run block, so there
    is no cause to read and no artifact window to trust — the verdict falls back to the protocol
    violation rather than guessing from a previous attempt's output.
    """
    if not log_text:
        return None
    claims = list(_CLAIM_SESSION_RE.finditer(log_text))
    if claims:
        return log_text[claims[-1].end():]
    summaries = list(_SUMMARY_SESSION_RE.finditer(log_text))
    if not summaries:
        return None
    start = summaries[-2].end() if len(summaries) >= 2 else 0
    return log_text[start:summaries[-1].start()]


def _git_probe(workspace: Path, *args: str) -> Optional[str]:
    """Bounded ``git -C <ws> <args>`` stdout; None on any failure (never raises)."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(workspace), *args],
            capture_output=True, text=True, timeout=_GIT_PROBE_TIMEOUT_SECONDS, check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _relative(path: Path, workspace: Path) -> str:
    """Path relative to the workspace: no absolute home paths in ``last_failure_error``."""
    try:
        return str(path.relative_to(workspace))
    except ValueError:
        return path.name


def _worktree_evidence(workspace: Path, since: float) -> list[str]:
    """Dirty paths edited during the run, else a HEAD commit made during the run.

    ``git status`` is authoritative for "edited but not filed" and immune to any entry cap.
    Each reported path is time-windowed where it still exists, so old dirt carried over from an
    earlier attempt is not booked as this run's work; a path that no longer exists counts as
    this run's (deleted work is still work).
    """
    status = _git_probe(workspace, "status", "--porcelain", "--untracked-files=normal")
    hits: list[str] = []
    for line in (status or "").splitlines():
        entry = line[3:].strip() if len(line) > 3 else ""
        if not entry:
            continue
        path = workspace / entry.split(" -> ")[-1]
        try:
            if path.stat().st_mtime < since:
                continue
        except OSError:
            pass
        hits.append(_relative(path, workspace))
        if len(hits) >= _EVIDENCE_LIMIT:
            return hits
    if hits:
        return hits
    head = _git_probe(workspace, "log", "-1", "--format=%ct")
    try:
        if head and int(head.strip()) >= int(since):
            return ["HEAD committed during this run"]
    except (TypeError, ValueError):
        return []
    return []


def _scratch_evidence(workspace: Path, since: float) -> list[str]:
    """Non-empty regular files in a scratch workspace whose mtime is inside the run window."""
    deadline = time.monotonic() + _EVIDENCE_MAX_SECONDS
    hits: list[str] = []
    seen = 0
    stack: list[tuple[Path, int]] = [(workspace, 0)]
    while stack and seen < _EVIDENCE_MAX_ENTRIES and time.monotonic() < deadline:
        current, depth = stack.pop()
        try:
            it = os.scandir(current)
        except OSError:
            continue
        with it:
            for entry in it:
                seen += 1
                if seen >= _EVIDENCE_MAX_ENTRIES or time.monotonic() >= deadline:
                    break
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name not in _EVIDENCE_SKIP_DIRS and depth + 1 <= _EVIDENCE_MAX_DEPTH:
                            stack.append((Path(entry.path), depth + 1))
                        continue
                    stat = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.st_size > 0 and stat.st_mtime >= since:
                    hits.append(_relative(Path(entry.path), workspace))
                    if len(hits) >= _EVIDENCE_LIMIT:
                        return hits
    return hits


def _workspace_evidence(
    workspace_path: Optional[str], kind: Optional[str], since: Optional[float],
) -> list[str]:
    """Relative paths of work this run left in its workspace; ``[]`` on any doubt.

    Kind-aware: a git worktree is probed through ``git status`` / ``git log -1`` (an mtime walk
    measured 142 ms and 5 000 capped entries without a hit on a real worktree), a scratch
    workspace through a bounded walk. Every failure path returns ``[]``, so a doubtful probe
    books the protocol violation rather than a false ``work_present``.
    """
    if not workspace_path or since is None:
        return []
    try:
        workspace = Path(workspace_path)
        if not workspace.is_dir():
            return []
        since_epoch = float(since)
        if kind == "worktree":
            return _worktree_evidence(workspace, since_epoch)
        return _scratch_evidence(workspace, since_epoch)
    except (OSError, ValueError):
        return []


def _work_present_error(evidence: list[str]) -> str:
    """The retry worker's instruction for a run that landed work but filed no handoff."""
    return (
        "worker exited cleanly (rc=0) after landing work but without a terminal kanban "
        "call — recorded as work_present, not a crash. Evidence in the task workspace: "
        f"{', '.join(evidence)}. Verify these files before redoing the work, then file "
        "the handoff."
    )


@dataclass
class _DeadWorker:
    """How ``detect_crashed_workers`` should book one dead worker."""

    kind: str
    code: Optional[int]
    error_text: str
    event_kind: str
    event_payload: dict
    protocol_violation: bool = False
    rate_limited: bool = False
    terminal_provider: bool = False
    """``KANBAN_TERMINAL_PROVIDER_EXIT_CODE``: the provider rejected the worker's
    credential/model — trips the breaker on this first occurrence."""
    work_present: bool = False
    """A clean exit with artifact evidence in the run window but no landed terminal call:
    the work exists, the paperwork is missing."""
    evidence: list[str] = field(default_factory=list)
    """Workspace-relative paths that carry the evidence for ``work_present``."""
    infrastructure: bool = False
    """The run died because the HOST (gateway owner) did: the run is recorded, the
    card is not charged, and ``check_respawn_guard`` spaces the retry."""
    infrastructure_class: Optional[str] = None
    """Closed-vocabulary token from :func:`_host_loss_class`; ``None`` unless
    ``infrastructure``. Decided once, in :func:`_classify_dead_worker`."""

    @property
    def run_outcome(self) -> str:
        # A rate-limited requeue is recorded as ``rate_limited`` so board history
        # doesn't show a phantom crash for a quota wall; landed work without a
        # handoff is ``work_present`` so it isn't shown as one either.
        if self.rate_limited:
            return "rate_limited"
        if self.work_present:
            return "work_present"
        return "crashed"


def _classify_dead_worker(
    pid: int, claimer: Optional[str], exit_code=None, *, task_id: Optional[str] = None,
    board: Optional[str] = None, workspace_kind: Optional[str] = None,
    workspace_path: Optional[str] = None, run_started_at: Optional[float] = None,
    log_text: Optional[str] = None,
) -> _DeadWorker:
    """Map a dead worker's reaped exit status to its reclaim bookkeeping.

    A clean exit or a crash carries the worker's own last output (``worker_output``
    in the event payload, appended to the error text) so the board and the retry
    worker see WHY instead of a bare label; a rate-limited requeue does not need it.
    """
    dead = _classify_dead_worker_exit(
        pid, claimer, exit_code, task_id=task_id, board=board,
        workspace_kind=workspace_kind, workspace_path=workspace_path,
        run_started_at=run_started_at, log_text=log_text,
    )
    if task_id and not dead.rate_limited:
        # Quote only THIS run's text: the whole 200 KB log may hold earlier attempts whose
        # exit summary would otherwise be mistaken for this one (and whose prose would surface
        # on the board as if this worker had said it). No attributable run block -> the bounded
        # tail, exactly what the diagnostic read before.
        source = _kbd._run_scoped_log_segment(log_text)
        if source is None and log_text:
            source = log_text[-_WORKER_OUTPUT_TAIL_BYTES:]
        worker_output = _kbd._worker_final_output(task_id, board=board, log_text=source)
        if worker_output:
            dead.error_text += f"{_kbd.WORKER_OUTPUT_SEP}{worker_output!r}"
            dead.event_payload["worker_output"] = worker_output
    # The ONE place the class is decided. A card-content verdict always outranks a
    # host-loss verdict: a quota wall, a clean exit that skipped the handoff, landed
    # work without a handoff, or a rejected provider credential is about the card or
    # the provider, never about the host — even when the tail quotes gateway text.
    if dead.rate_limited or dead.protocol_violation or dead.work_present or dead.terminal_provider:
        cls = None
    else:
        cls = _host_loss_class(dead.event_payload.get("worker_output"))
    if cls:
        dead.infrastructure = True
        dead.infrastructure_class = cls
        dead.event_payload["infrastructure"] = True
        dead.event_payload["infrastructure_class"] = cls
    return dead


def _classify_clean_exit(
    pid: int,
    claimer: Optional[str],
    code: int,
    *,
    workspace_kind: Optional[str] = None,
    workspace_path: Optional[str] = None,
    run_started_at: Optional[float] = None,
    log_text: Optional[str] = None,
) -> _DeadWorker:
    """``rc=0`` with the card still ``running``: cause first, evidence second, violation last.

    A provider wall is tested BEFORE artifact evidence on purpose: in the audited runs the 429
    landed after the work, so booking ``work_present`` first would requeue the card straight
    into a proven-exhausted provider. ``rate_limited`` takes the cooldown and hands the evidence
    to the retry worker through metadata instead.
    """
    segment = _kbd._run_scoped_log_segment(log_text)
    if segment is not None and _PROVIDER_WALL_RE.search(segment):
        payload: dict = {"pid": pid, "claimer": claimer, "exit_code": code}
        evidence = _kbd._workspace_evidence(workspace_path, workspace_kind, run_started_at)
        if evidence:
            payload["evidence"] = evidence
        return _DeadWorker(
            "clean_exit", code,
            f"pid {pid} exited cleanly on a provider quota/usage wall (rc=0) — requeued as "
            "rate_limited without counting a failure",
            "rate_limited", payload, rate_limited=True, evidence=evidence,
        )
    if segment is not None:
        evidence = _kbd._workspace_evidence(workspace_path, workspace_kind, run_started_at)
        if evidence:
            return _DeadWorker(
                "clean_exit", code, _work_present_error(evidence), "work_present",
                {
                    "pid": pid, "claimer": claimer, "exit_code": code,
                    "work_present": True, "evidence": evidence,
                },
                work_present=True, evidence=evidence,
            )
    # rc=0 with nothing landed and nothing left behind: today's verdict, with text that
    # names every terminal tool (derived from the guard's own set).
    return _DeadWorker(
        "clean_exit", code, _kbd._protocol_violation_error(), "protocol_violation",
        # ``protocol_violation`` is the durable marker for
        # _protocol_violation_streak: _end_run copies this payload into the
        # run metadata.
        {"pid": pid, "claimer": claimer, "exit_code": code, "protocol_violation": True},
        protocol_violation=True,
    )


def _classify_dead_worker_exit(
    pid: int,
    claimer: Optional[str],
    exit_code=None,
    *,
    task_id: Optional[str] = None,
    board: Optional[str] = None,
    workspace_kind: Optional[str] = None,
    workspace_path: Optional[str] = None,
    run_started_at: Optional[float] = None,
    log_text: Optional[str] = None,
) -> _DeadWorker:
    """Exit status -> reclaim bookkeeping, before the worker's own words are folded in.

    ``exit_code`` is the authority's exact-run result for a managed worker (a child of the
    profile owner, never of this dispatcher, so it cannot be reaped here). Otherwise the reap
    registry only knows children of THIS process; a per-tick dispatcher reads the exit trailer
    the worker left in its log instead, so the same death gets the same booking (protocol
    violation / rate-limit requeue / crash) as under the gateway-embedded dispatcher. A worker
    that never reached its exit epilogue (killed, OOM) leaves no trailer and stays a plain crash.

    ``workspace_kind`` / ``workspace_path`` / ``run_started_at`` feed the clean-exit evidence
    probe only; they are read from the task row and the current run by the sweep.
    """
    kind, code = _kbd._classify_worker_exit(pid)
    if exit_code is not None:
        kind, code = _kbd._exit_code_kind(int(exit_code))
    elif kind == "unknown" and task_id:
        logged = _kbd._worker_log_exit_code(task_id, board=board)
        if logged is not None:
            kind, code = _kbd._exit_code_kind(logged)
    if kind == "clean_exit":
        # rc=0 while still ``running``: usually the work succeeded and only the
        # paperwork was skipped; the corrective sentence reaches the retry
        # worker via ``build_worker_context``.
        return _classify_clean_exit(
            pid, claimer, code,
            workspace_kind=workspace_kind, workspace_path=workspace_path,
            run_started_at=run_started_at, log_text=log_text,
        )
    if kind == "rate_limited":
        # Quota wall — NOT a task failure. Release to the source phase and do
        # NOT count a failure so a long quota window can't trip the breaker.
        return _DeadWorker(
            kind, code,
            f"pid {pid} exited rate-limited (quota wall) — requeued without counting a failure",
            "rate_limited",
            {"pid": pid, "claimer": claimer, "exit_code": code},
            rate_limited=True,
        )
    if kind == "terminal_provider":
        # The worker classified its own provider failure as unhealable (credential
        # revoked, model gone): every further spawn would hit the same wall, so
        # ``_account_crashes`` trips the breaker now instead of after ``failure_limit``.
        return _DeadWorker(
            kind, code,
            f"pid {pid} exited on a terminal provider error (exit {code}): the provider rejected "
            "this profile's credential or model — fix the configuration, then unblock.",
            "crashed",
            {"pid": pid, "claimer": claimer, "exit_kind": kind, "exit_code": code, "terminal_provider": True},
            terminal_provider=True,
        )
    if kind == "nonzero_exit":
        error_text = f"pid {pid} exited with code {code}"
    elif kind == "signaled":
        error_text = f"pid {pid} killed by signal {code}"
    else:
        error_text = f"pid {pid} not alive"
    event_payload = {"pid": pid, "claimer": claimer}
    if code is not None and kind != "unknown":
        event_payload["exit_kind"] = kind
        event_payload["exit_code"] = code
    return _DeadWorker(kind, code, error_text, "crashed", event_payload)


@dataclass
class _ReclaimCandidate:
    """One dead worker selected in phase 1, classified in phase 2, booked in phase 3."""

    task_id: str
    assignee: Optional[str]
    pid: int
    claim_lock: str
    workspace_kind: Optional[str]
    workspace_path: Optional[str]
    run_started_at: Optional[float]
    exit_code: Optional[int]


@dataclass
class _CrashSweep:
    """Everything ``detect_crashed_workers`` collects inside its reclaim txn."""

    crashed: list[str] = field(default_factory=list)
    rate_limited: list[str] = field(default_factory=list)
    # Booked ``work_present``: landed work, missing handoff. NOT crashes (the work
    # exists); they are requeued like a protocol violation and counted by the
    # violation-only streak so a card that never files still reaches ``gave_up``.
    work_present: list[str] = field(default_factory=list)
    # Host-caused worker deaths booked in this sweep (the run is recorded, the card
    # is not charged). ``infrastructure_burst`` maps the board to that count when it
    # reaches ``_INFRASTRUCTURE_BURST_MIN`` — a host outage, answered with wider
    # retry spacing and one loud log line, never with a sticky flag.
    infrastructure: list[str] = field(default_factory=list)
    infrastructure_burst: dict[str, int] = field(default_factory=dict)
    # ``(task_id, pid, claimer, dead_worker)``: accounted after the txn via
    # ``_record_task_failure`` (needs its own write_txn). ``work_present`` entries
    # ride here too: they are accounting work, not crash reporting.
    crash_details: list[tuple[str, int, str, _DeadWorker]] = field(default_factory=list)
    # Worker-exit observer payloads, fired only after every reclaim/accounting
    # txn has committed.
    exited_hook_payloads: list[dict] = field(default_factory=list)


def _run_window_start(conn: sqlite3.Connection, row) -> Optional[float]:
    """Epoch start of the task's current run, falling back to its claim start.

    Every artifact timestamp must fall inside this window. The run row is the attempt's
    own clock (``tasks.started_at`` only says when the claim began, which for a retried
    card is the same thing — but the run row survives a re-claim ordering accident).
    """
    run_id = _kb._row_get(row, "current_run_id")
    if run_id is not None:
        try:
            run_row = conn.execute(
                "SELECT started_at FROM task_runs WHERE id = ?", (int(run_id),)
            ).fetchone()
        except (sqlite3.Error, TypeError, ValueError):
            run_row = None
        started = _kb._to_epoch(_kb._row_get(run_row, "started_at"))
        if started is not None:
            return started
    return _kb._to_epoch(_kb._row_get(row, "started_at"))


def _reclaim_dead_workers(conn: sqlite3.Connection, board: Optional[str] = None) -> _CrashSweep:
    """Release every host-local ``running`` task whose worker PID is dead.

    Three phases, because the artifact probe is filesystem/git work and must not run under the
    board write lock — a capped mtime walk inside ``write_txn`` measured 142 ms on a real
    worktree and still false-negatived on a deep edit:

    1. select + the liveness/ownership gates (same txn shape as before);
    2. classify with NO transaction: exit kind, run-scoped log segment, workspace evidence;
    3. re-take the write txn and book through the existing conditional UPDATE, which already
       tolerates a lost race (``rowcount != 1``).

    Only the filesystem/git work moved out. ``_worker_alive`` and ``owner_reclaim_blocked`` stay
    on the connection that owns the claim decision, so no new locking primitive is introduced.
    """
    sweep = _CrashSweep()
    candidates: list[_ReclaimCandidate] = []
    with _kb.write_txn(conn):
        rows = conn.execute(
            "SELECT id, worker_pid, worker_started_at, claim_lock, started_at, assignee, "
            "workspace_kind, workspace_path, current_run_id "
            "FROM tasks "
            "WHERE status = 'running' AND worker_pid IS NOT NULL"
        ).fetchall()
        host_prefix = _kb._host_prefix()
        from hermes_cli.kanban_owner_recovery import apply_attempt_note, managed_run_exit_code, owner_reclaim_blocked
        for row in rows:
            lock = row["claim_lock"] or ""
            if not lock.startswith(host_prefix):
                continue
            # Launch-window grace so a freshly-spawned worker isn't reclaimed
            # before its PID is visible on /proc.
            started_at = _kb._to_epoch(_kb._row_get(row, "started_at"))
            if started_at is not None and time.time() - started_at < _kb._resolve_crash_grace_seconds():
                continue
            if _kbd._worker_alive(row["worker_pid"], _kb._row_get(row, "worker_started_at")):
                continue
            # An ambiguous receipt holds the card while the attempt may still run; once nothing
            # can be executing it (a dead bound interpreter, or a run that never bound one): crash.
            if owner_reclaim_blocked(conn, row["id"], crash_sweep=True):
                continue

            pid = int(row["worker_pid"])
            # A managed run's authority-recorded exit (its bound interpreter's, under this claim).
            exit_code = managed_run_exit_code(conn, row["id"], pid, row["claim_lock"])
            candidates.append(_ReclaimCandidate(
                task_id=row["id"],
                assignee=_kb._row_get(row, "assignee"),
                pid=pid,
                claim_lock=row["claim_lock"],
                workspace_kind=_kb._row_get(row, "workspace_kind"),
                workspace_path=_kb._row_get(row, "workspace_path"),
                run_started_at=_run_window_start(conn, row),
                exit_code=exit_code,
            ))

    # Phase 2 — outside every transaction: reading the worker log and probing the workspace
    # (git subprocess / mtime walk) must never extend the board lock's hold time.
    bookings: list[tuple[_ReclaimCandidate, _DeadWorker]] = []
    for cand in candidates:
        try:
            log_text = _kb.read_worker_log(
                cand.task_id, tail_bytes=_RUN_SEGMENT_TAIL_BYTES, board=board,
            )
        except (OSError, RuntimeError, ValueError):
            log_text = None
        dead = _classify_dead_worker(
            cand.pid, cand.claim_lock, cand.exit_code, task_id=cand.task_id, board=board,
            workspace_kind=cand.workspace_kind, workspace_path=cand.workspace_path,
            run_started_at=cand.run_started_at, log_text=log_text,
        )
        if dead.infrastructure:
            # Pre-close on purpose: phase 3's ``_end_run`` is the only writer of this
            # run's metadata, so the streak is computed here, while the run is still
            # open — hence ``1 +`` (it counts the run being booked, never N-1).
            _fc.stamp_infrastructure_streak(dead, 1 + _kbd._infrastructure_streak_before(conn, cand.task_id))
        bookings.append((cand, dead))

    # Burst pass: the same host failure 3+ times in ONE sweep is a host outage, not
    # three bad cards. Stamp every classified run (spacing for the guard) and say it
    # once, loudly. Deliberately no block, no sticky flag, no per-card bound.
    infra = [d for _, d in bookings if getattr(d, "infrastructure", False)]
    burst = len(infra)
    if infra:
        cooldown = min(
            _kb._resolve_rate_limit_cooldown_seconds() * max(1, min(burst, 3)), 3600
        )
        for d in infra:
            d.event_payload["infrastructure_burst"] = burst >= _INFRASTRUCTURE_BURST_MIN
            d.event_payload["infrastructure_burst_count"] = burst
            d.event_payload["infrastructure_cooldown_seconds"] = cooldown
    if burst >= _INFRASTRUCTURE_BURST_MIN:
        _kb._log.warning(
            "kanban crash sweep: %d host-caused worker deaths in one sweep (classes=%s) "
            "— booking as infrastructure, no retry budget charged",
            burst, sorted({d.infrastructure_class for d in infra}),
        )

    # Phase 3 — book, re-checking the claim this decision was made for.
    with _kb.write_txn(conn):
        for cand, dead in bookings:
            # Upstream's owner-attempt note, folded into the two-phase booking: the read stays
            # outside this transaction, only the payload mutation happens here.
            apply_attempt_note(conn, cand.task_id, cand.pid, dead)
            retry_status = _kb._retry_status_for_run(conn, cand.task_id)
            dead.event_payload["retry_status"] = retry_status
            cur = conn.execute(
                "UPDATE tasks SET status = ?, claim_lock = NULL, "
                "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL "
                "WHERE id = ? AND status = 'running' "
                "  AND worker_pid = ? AND claim_lock IS ?",
                (retry_status, cand.task_id, cand.pid, cand.claim_lock),
            )
            if cur.rowcount != 1:
                continue
            run_id = _kb._end_run(
                conn, cand.task_id,
                outcome=dead.run_outcome, status=dead.run_outcome,
                error=dead.error_text,
                metadata=dict(dead.event_payload),
            )
            _kb._append_event(conn, cand.task_id, dead.event_kind, dead.event_payload, run_id=run_id)
            sweep.exited_hook_payloads.append({
                "task_id": cand.task_id,
                "assignee": cand.assignee,
                "run_id": run_id,
                "worker_pid": cand.pid,
                "exit_kind": dead.kind,
                "exit_code": dead.code,
                "outcome": dead.run_outcome,
                "retry_status": retry_status,
            })
            if dead.rate_limited or dead.protocol_violation or dead.work_present:
                # Stamp last_failure_error WITHOUT touching ``consecutive_failures``:
                # a rate-limited requeue must show ``check_respawn_guard`` a quota
                # blocker; a below-budget protocol violation or ``work_present`` never
                # reaches ``_record_task_failure`` (which stamps this column), yet the
                # board UI and retry worker need the corrective message.
                conn.execute(
                    "UPDATE tasks SET last_failure_error = ? WHERE id = ?",
                    (dead.error_text[:500], cand.task_id),
                )
            if dead.rate_limited:
                sweep.rate_limited.append(cand.task_id)
            elif dead.work_present:
                sweep.work_present.append(cand.task_id)
                sweep.crash_details.append((cand.task_id, cand.pid, cand.claim_lock, dead))
            else:
                sweep.crashed.append(cand.task_id)
                sweep.crash_details.append((cand.task_id, cand.pid, cand.claim_lock, dead))
            if dead.infrastructure:
                sweep.infrastructure.append(cand.task_id)
                if dead.event_payload.get("infrastructure_burst"):
                    board_name = board or _kb.get_current_board()
                    sweep.infrastructure_burst[board_name] = (
                        sweep.infrastructure_burst.get(board_name, 0)
                        + 1
                    )
    return sweep




# Late-bound origin namespaces (see module docstring); imported LAST so both modules are
# fully populated before this module binds them.
import hermes_cli.kanban_db as _kb
import hermes_cli.kanban_db_dispatch as _kbd
