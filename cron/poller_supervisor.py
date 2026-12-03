"""One supervisor process, N poll predicates: replaces a spawn-per-poller cron fan-out.

WHY THIS EXISTS
    A watchdog that wakes every five minutes to find nothing to say costs a full interpreter boot
    and a fresh ledger row *per poller* — on the reference 4-core Pi the four kanban pollers
    measured 712 executions/day (997 ledger rows in 31 h, 975 of them suppressed). Nothing about
    that needs a process: the predicates are read-only board/state checks that almost always
    answer "quiet".

    So the pollers stop being cron jobs and become *predicates* of one long-lived supervisor:

    * one thread in the running gateway evaluates every configured predicate in-process on its
      own interval — the exact interval its cron job carried, never shorter;
    * a predicate keeps its own script, byte for byte, and its own state file, so the threshold
      and the delivery/suppression semantics stay the job's, not this module's;
    * a quiet predicate writes no ledger row at all (the ledger stays for real attempts);
    * a non-empty payload is delivered through the SAME seam a ``no_agent`` job uses today
      (``cron.scheduler_delivery._deliver_result``), so a predicate that self-delivers keeps
      self-delivering and one that only prints keeps being delivered by the scheduler.

    It is off unless ``cron.poller_supervisor.enabled`` is true AND predicates are declared, and
    the individual jobs can be re-enabled by pausing the supervisor and resuming them — no code
    revert. Rollout/revert: ``website/docs/user-guide/features/cron.md``.

INVARIANTS (each answers a failure this card exists to prevent)
    * **No predicate is silently dropped.** Every tick visits every due predicate; an exception,
      ``SystemExit``, unimportable script or missing entry point becomes a recorded ``failed``
      outcome (loud, with the original error text) and the predicate stays due. One predicate
      timing out cannot starve its siblings: each runs on its own worker thread with its own
      join timeout.
    * **No double delivery.** A payload is delivered in-process (never handed to a second
      process), at most one payload per predicate is outstanding, and an undelivered payload is
      persisted so the next tick retries *that* payload instead of re-evaluating the predicate
      and stacking a duplicate. Predicates are single-flight: a worker still running when its
      timeout expires blocks a second copy until it exits.
    * **No lost schedule.** ``last_attempt`` is persisted before the side effects and compared on
      the wall clock; a clock that stepped backwards makes the predicate due rather than stalled,
      and a long gap runs the predicate once (never a burst).
    * **Per-home scope.** State, config and script paths resolve under the home the tick is bound
      to; the loop binds ``_profile_cron_scope(home)`` exactly like the cron ticker beside it.
"""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import io
import json
import logging
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from hermes_cli.config_backend import ConfigBackendUnavailable

logger = logging.getLogger(__name__)

CONFIG_KEY = "poller_supervisor"
STATE_FILENAME = "poller_supervisor_state.json"
# A predicate is a poll: the cron jobs it replaces were bounded by the cron script timeout
# (3600 s), but a poll that needs 120 s has already failed its purpose. The bound exists so one
# hung predicate reports ``timeout`` instead of stalling the supervisor forever.
DEFAULT_PREDICATE_TIMEOUT_SECONDS = 120.0
# How often the loop re-reads config and re-enumerates homes. Not a predicate interval:
# predicates are due-checked against their own.
DEFAULT_POLL_SECONDS = 5.0
# A persisted undelivered payload is bounded so a runaway digest cannot grow the state file.
MAX_PENDING_PAYLOAD_CHARS = 1500
# An undelivered payload is retried on its own backoff, NOT on every loop cycle: a delivery
# target that is down for an hour would otherwise cost ~720 attempts and 720 warnings, and each
# attempt presses the same failing transport. The first retry waits the base delay, then doubles
# to the cap — long enough to stop hammering, short enough that an alert lands in the same hour.
PENDING_RETRY_BASE_SECONDS = 30.0
PENDING_RETRY_MAX_SECONDS = 900.0


class PollerConfigError(ValueError):
    """A ``cron.poller_supervisor`` block that would silently not run what was configured."""


class PollerOutcome(str, Enum):
    QUIET = "quiet"              # ran, produced no payload (the 975/997 suppression case)
    DELIVERED = "delivered"      # ran, payload handed to delivery (or self-delivered)
    UNDELIVERED = "undelivered"  # ran, payload could not be delivered; retried from state
    FAILED = "failed"            # predicate raised / exited non-zero / script unusable
    TIMEOUT = "timeout"          # predicate exceeded its join timeout
    SKIPPED = "skipped"          # still single-flighted by a previous run


@dataclass(frozen=True)
class PollerSpec:
    """One poll predicate: its script, its interval, and how its output travels.

    ``interval_seconds`` is the cron expression's period converted to seconds by whoever wrote
    the config — the supervisor never rounds it up or down. ``self_delivering`` means the script
    sends its own alert (a direct REST post today) and its stdout is log-only.
    """

    name: str
    script: Path
    interval_seconds: float
    entry: str = "main"
    self_delivering: bool = False
    deliver: str = "local"
    legacy_job_id: Optional[str] = None
    timeout_seconds: float = DEFAULT_PREDICATE_TIMEOUT_SECONDS
    # ``argv`` for the entry: pass words when a script takes CLI options. An entry that declares
    # one required positional parameter (``def main(argv)`` — several pollers do) receives this
    # list even when empty, because that is how the script's own ``__main__`` calls it.
    argv: tuple[str, ...] = ()

    def job_shape(self) -> dict[str, Any]:
        """The ``no_agent`` job dict ``_deliver_result`` needs, built from the predicate spec.

        Delivery resolves ``deliver``/``name``/``id`` only. Keeping the legacy job id makes the
        task name and the ``job_id:`` header in the delivered message identical to the job the
        predicate replaces.
        """
        return {
            "id": self.legacy_job_id or f"poller:{self.name}",
            "name": self.name,
            "deliver": self.deliver,
        }


@dataclass
class PredicateState:
    last_attempt: Optional[float] = None
    last_success: Optional[float] = None
    last_outcome: Optional[str] = None
    last_error: Optional[str] = None
    consecutive_failures: int = 0
    runs: int = 0
    pending: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "last_attempt": self.last_attempt,
            "last_success": self.last_success,
            "last_outcome": self.last_outcome,
            "last_error": self.last_error,
            "consecutive_failures": self.consecutive_failures,
            "runs": self.runs,
            "pending": self.pending,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> PredicateState:
        if not isinstance(raw, dict):
            return cls()
        state = cls()
        state.last_attempt = _opt_float(raw.get("last_attempt"))
        state.last_success = _opt_float(raw.get("last_success"))
        outcome = raw.get("last_outcome")
        state.last_outcome = outcome if isinstance(outcome, str) else None
        error = raw.get("last_error")
        state.last_error = error if isinstance(error, str) else None
        failures = raw.get("consecutive_failures")
        state.consecutive_failures = failures if isinstance(failures, int) and failures >= 0 else 0
        runs = raw.get("runs")
        state.runs = runs if isinstance(runs, int) and runs >= 0 else 0
        pending = raw.get("pending")
        state.pending = pending if isinstance(pending, dict) else None
        return state


@dataclass
class PollerRun:
    name: str
    outcome: PollerOutcome
    started_at: float
    duration: float = 0.0
    payload_chars: int = 0
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "outcome": self.outcome.value,
            "started_at": self.started_at,
            "duration": round(self.duration, 3),
            "payload_chars": self.payload_chars,
            "error": self.error,
        }


def _opt_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    return float(value) if isinstance(value, (int, float)) else None


# ---------------------------------------------------------------------------
# Script predicates: load a standalone script as a module, call its entry, capture its output.
# ---------------------------------------------------------------------------

_LOAD_LOCK = threading.Lock()
_MODULE_CACHE: dict[tuple[str, int], Any] = {}


def _slug(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)


def load_script_module(spec: PollerSpec) -> Any:
    """Import ``spec.script`` as a throwaway module (cached by path + mtime).

    Mirrors ``python script.py`` closely enough for these scripts: the script's own directory is
    on ``sys.path`` while its body runs (so a sibling import works), and the module executes once
    per (path, mtime) so a 45 KB watchdog is parsed once per process, not once per poll.
    """
    path = Path(spec.script)
    if not path.is_file():
        raise PollerConfigError(f"predicate {spec.name!r}: script not found: {path}")
    stamp = path.stat().st_mtime_ns
    key = (str(path), stamp)
    with _LOAD_LOCK:
        cached = _MODULE_CACHE.get(key)
        if cached is not None:
            return cached
        module_name = f"hermes_poller_{_slug(spec.name)}"
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        if module_spec is None or module_spec.loader is None:
            raise PollerConfigError(f"predicate {spec.name!r}: not an importable script: {path}")
        module = importlib.util.module_from_spec(module_spec)
        script_dir = str(path.parent)
        inserted = script_dir not in sys.path
        if inserted:
            sys.path.insert(0, script_dir)
        try:
            sys.modules[module_name] = module
            module_spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
        finally:
            if inserted:
                with contextlib.suppress(ValueError):
                    sys.path.remove(script_dir)
        for stale in [k for k in _MODULE_CACHE if k[0] == str(path) and k != key]:
            _MODULE_CACHE.pop(stale, None)
        _MODULE_CACHE[key] = module
        return module


class _ThreadStream(io.TextIOBase):
    """A stream whose writes are buffered for ONE thread and forwarded for every other.

    ``sys.stdout``/``sys.stderr`` are process globals, and a predicate runs beside the gateway's
    own threads. A plain ``redirect_stdout`` around a poll would take a *different* thread's
    ``print`` as the predicate's payload (turning a quiet poll into a spurious delivery) and a
    plain ``redirect_stderr`` would swallow gateway log lines for the whole poll. Routing by
    thread identity keeps the capture to the predicate that owns it.
    """

    def __init__(self, real: Any, buffer: io.StringIO, thread_id: int) -> None:
        self._real = real
        self._buffer = buffer
        self._thread_id = thread_id

    def write(self, text: str) -> int:
        if threading.get_ident() == self._thread_id:
            return self._buffer.write(text)
        return self._real.write(text)

    def flush(self) -> None:
        self._real.flush()

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    @property
    def encoding(self) -> str:
        return getattr(self._real, "encoding", None) or "utf-8"

    def fileno(self) -> int:
        # Redirected streams have no descriptor; same contract as io.StringIO.
        raise io.UnsupportedOperation("fileno")


def _with_stderr(message: str, stderr: io.StringIO) -> str:
    detail = stderr.getvalue().strip()
    return f"{message}\n{detail}" if detail else message


def run_script_predicate(spec: PollerSpec) -> tuple[str, Optional[str]]:
    """Run one predicate; return ``(payload, error)``.

    The script's stdout IS its payload — the contract ``no_agent`` jobs already have — so a
    script needs no API change to become a predicate. ``SystemExit(0)`` is success (several of
    these scripts exit 0 after printing nothing); a non-zero exit, a non-zero **return** or an
    exception is a failure whose output is kept as the error text, because a watchdog that died
    is the worst outcome to hide. The return matters on its own: ``def main(argv=None) -> int``
    is how both kanban watchdogs are written, and ``python script.py`` turns that value into the
    process exit code — so discarding it would report a failed poll as a delivered alert.
    """
    module = load_script_module(spec)
    entry = getattr(module, spec.entry, None)
    if not callable(entry):
        raise PollerConfigError(
            f"predicate {spec.name!r}: {Path(spec.script).name} has no callable {spec.entry}()"
        )
    out, err = io.StringIO(), io.StringIO()
    thread_id = threading.get_ident()
    # A script that parses ``sys.argv`` (both kanban watchdogs do) must see what ``python
    # script.py`` would show it — its own path plus its declared argv, never the supervisor's
    # command line. Without this swap an in-process poll dies on `unrecognized arguments`.
    saved_out, saved_err, saved_argv = sys.stdout, sys.stderr, sys.argv
    sys.stdout = _ThreadStream(saved_out, out, thread_id)
    sys.stderr = _ThreadStream(saved_err, err, thread_id)
    sys.argv = [str(Path(spec.script)), *spec.argv]
    result: Any = None
    try:
        result = entry(*_entry_argv(entry, spec))
    except SystemExit as exc:
        code = exc.code
        if code not in (None, 0):
            return out.getvalue(), _with_stderr(f"SystemExit({code!r})", err)
        return out.getvalue(), None
    except BaseException as exc:  # health: allow BLE001 -- a predicate script is untrusted code; its
        # exception (including SystemExit from a deeper frame) must become THIS predicate's recorded
        # failure, not unwind the supervisor thread and drop its three siblings.
        return out.getvalue(), _with_stderr(
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}", err
        )
    finally:
        sys.stdout, sys.stderr, sys.argv = saved_out, saved_err, saved_argv
    if isinstance(result, int) and not isinstance(result, bool) and result != 0:
        return out.getvalue(), _with_stderr(f"exit status {result}", err)
    return out.getvalue(), None


def _entry_argv(entry: Callable[..., Any], spec: PollerSpec) -> tuple[Any, ...]:
    """Arguments for a predicate entry point.

    ``def main()`` is the common shape; ``def main(argv)`` is how a script that takes options
    exposes itself (``kanban-scheduled-wake.py`` does). The latter gets the spec's argv list —
    empty by default — instead of a TypeError that would look like a broken predicate.
    """
    try:
        params = list(inspect.signature(entry).parameters.values())
    except (TypeError, ValueError):
        return spec.argv
    positional = [
        param
        for param in params
        if param.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if not positional:
        # ``def main()``: the script reads sys.argv (already swapped) and takes no arguments.
        return ()
    if len(positional) == 1 and positional[0].name in ("argv", "args"):
        # ``def main(argv)``: the script's own ``__main__`` passes ``sys.argv[1:]``.
        return (list(spec.argv),)
    return spec.argv


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def specs_from_config(cron_cfg: Any, *, home: Path) -> list[PollerSpec]:
    """Build the predicate list from a ``cron.poller_supervisor`` mapping.

    Fails closed on anything ambiguous: a supervisor that half-runs is how a predicate gets
    silently dropped, which is the failure mode this module exists to prevent.
    """
    if not isinstance(cron_cfg, dict):
        raise PollerConfigError(
            f"cron.{CONFIG_KEY} must be a mapping, got {type(cron_cfg).__name__}"
        )
    raw_specs = cron_cfg.get("predicates")
    if not isinstance(raw_specs, list) or not raw_specs:
        raise PollerConfigError(
            f"no cron.{CONFIG_KEY}.predicates declared — list the pollers to supervise, or leave "
            f"cron.{CONFIG_KEY}.enabled false and keep running the individual cron jobs"
        )
    scripts_dir = Path(home) / "scripts"
    specs: list[PollerSpec] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_specs):
        if not isinstance(raw, dict):
            raise PollerConfigError(f"cron.{CONFIG_KEY}.predicates[{index}] must be a mapping")
        name = str(raw.get("name") or "").strip()
        if not name:
            raise PollerConfigError(f"cron.{CONFIG_KEY}.predicates[{index}].name is required")
        if name in seen:
            raise PollerConfigError(f"cron.{CONFIG_KEY}.predicates: duplicate name {name!r}")
        seen.add(name)
        script = str(raw.get("script") or "").strip()
        if not script:
            raise PollerConfigError(
                f"predicate {name!r}: script is required (a file under $HERMES_HOME/scripts)"
            )
        script_path = Path(script)
        if not script_path.is_absolute():
            script_path = scripts_dir / script_path
        interval = _opt_float(raw.get("interval_seconds"))
        if interval is None or interval <= 0:
            raise PollerConfigError(f"predicate {name!r}: interval_seconds must be > 0")
        timeout = _opt_float(raw.get("timeout_seconds"))
        if timeout is not None and timeout <= 0:
            raise PollerConfigError(f"predicate {name!r}: timeout_seconds must be > 0")
        argv = raw.get("argv") or []
        if not isinstance(argv, list) or any(not isinstance(word, (str, int, float)) for word in argv):
            raise PollerConfigError(f"predicate {name!r}: argv must be a list of strings")
        specs.append(
            PollerSpec(
                name=name,
                script=script_path,
                interval_seconds=interval,
                entry=str(raw.get("entry") or "main"),
                self_delivering=bool(raw.get("self_delivering", False)),
                deliver=str(raw.get("deliver") or "local"),
                legacy_job_id=(
                    str(raw["legacy_job_id"]) if raw.get("legacy_job_id") else None
                ),
                timeout_seconds=(
                    timeout if timeout is not None else DEFAULT_PREDICATE_TIMEOUT_SECONDS
                ),
                argv=tuple(str(word) for word in argv),
            )
        )
    return specs


def supervisor_config(config: Any) -> Optional[dict[str, Any]]:
    """The ``cron.poller_supervisor`` block of a loaded config, or None when absent."""
    if not isinstance(config, dict):
        return None
    cron_cfg = config.get("cron")
    if not isinstance(cron_cfg, dict):
        return None
    block = cron_cfg.get(CONFIG_KEY)
    return block if isinstance(block, dict) else None


def supervisor_enabled(block: Optional[dict[str, Any]]) -> bool:
    return bool(block and block.get("enabled"))


def poll_seconds(block: Optional[dict[str, Any]]) -> float:
    value = _opt_float((block or {}).get("poll_seconds"))
    return value if value and value > 0 else DEFAULT_POLL_SECONDS


# ---------------------------------------------------------------------------
# The supervisor
# ---------------------------------------------------------------------------


class PollerSupervisor:
    """Due-checking, single-flight, per-predicate-isolated runner over a fixed spec list."""

    def __init__(
        self,
        specs: Iterable[PollerSpec],
        *,
        state_path: Path,
        runner: Optional[Callable[[PollerSpec], tuple[str, Optional[str]]]] = None,
        deliver: Optional[Callable[[PollerSpec, str], Optional[str]]] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._specs = list(specs)
        self._state_path = Path(state_path)
        self._runner = runner or run_script_predicate
        self._deliver = deliver
        self._clock = clock
        self._lock = threading.Lock()
        self._workers: dict[str, threading.Thread] = {}
        self._state: dict[str, PredicateState] = {
            spec.name: PredicateState() for spec in self._specs
        }
        self._load_state()

    # -- state ------------------------------------------------------------

    def _load_state(self) -> None:
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            # A corrupt state file must not stop the pollers; it only costs one catch-up tick.
            logger.error(
                "Poller supervisor state at %s is unreadable (%s); starting fresh",
                self._state_path,
                exc,
            )
            return
        predicates = raw.get("predicates") if isinstance(raw, dict) else None
        if not isinstance(predicates, dict):
            return
        for name, entry in predicates.items():
            if name in self._state:
                self._state[name] = PredicateState.from_dict(entry)

    def _save_state(self) -> None:
        payload = {
            "version": 1,
            "updated_at": self._clock(),
            "predicates": {name: state.to_dict() for name, state in self._state.items()},
        }
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self._state_path)

    # -- scheduling -------------------------------------------------------

    def due_specs(self, now: Optional[float] = None) -> list[PollerSpec]:
        """Predicates whose interval has elapsed. A backwards clock means due, not stalled."""
        moment = self._clock() if now is None else now
        due = []
        for spec in self._specs:
            state = self._state[spec.name]
            if state.last_attempt is None:
                due.append(spec)
                continue
            elapsed = moment - state.last_attempt
            if elapsed < 0 or elapsed >= spec.interval_seconds:
                due.append(spec)
        return due

    def next_due_in(self, now: Optional[float] = None) -> Optional[float]:
        moment = self._clock() if now is None else now
        waits = []
        for spec in self._specs:
            last = self._state[spec.name].last_attempt
            if last is None:
                return 0.0
            waits.append(spec.interval_seconds - (moment - last))
        if not waits:
            return None
        return max(0.0, min(waits))

    # -- one tick ---------------------------------------------------------

    def tick(self, now: Optional[float] = None, *, force: bool = False) -> list[PollerRun]:
        """Evaluate every due predicate once. Serialized: two ticks never overlap.

        ``force`` ignores the interval (a measurement/ops path, never the loop).

        State is persisted after *each* predicate, not once per tick: the ledger of "this
        predicate already ran at T" must survive a crash between the predicate's side effect and
        the end of the tick, or the next tick re-evaluates it and a payload already delivered is
        delivered again.
        """
        with self._lock:
            moment = self._clock() if now is None else now
            runs: list[PollerRun] = []
            for spec in self._specs:
                run = self._tick_pending(spec)
                if run is not None:
                    runs.append(run)
                    self._save_state()
            due = self._specs if force else self.due_specs(moment)
            for spec in due:
                run = self._tick_one(spec, moment)
                if run is not None:
                    runs.append(run)
                    self._save_state()
            return runs

    def _tick_pending(self, spec: PollerSpec) -> Optional[PollerRun]:
        """Retry a payload that failed to leave last time before re-evaluating the predicate."""
        state = self._state[spec.name]
        pending = state.pending
        if not pending or not pending.get("payload") or self._deliver is None:
            return None
        moment = self._clock()
        next_retry = _opt_float(pending.get("next_retry_at"))
        if next_retry is not None and moment < next_retry:
            # Backoff: the loop re-checks every few seconds; the payload must not.
            return None
        started = moment
        error = self._deliver(spec, str(pending["payload"]))
        run = PollerRun(
            name=spec.name,
            outcome=PollerOutcome.DELIVERED if not error else PollerOutcome.UNDELIVERED,
            started_at=started,
            duration=self._clock() - started,
            payload_chars=len(str(pending["payload"])),
            error=error,
        )
        if error:
            attempts = int(pending.get("retry_attempts") or 0) + 1
            pending["retry_attempts"] = attempts
            pending["next_retry_at"] = moment + min(
                PENDING_RETRY_BASE_SECONDS * (2 ** (attempts - 1)),
                PENDING_RETRY_MAX_SECONDS,
            )
            logger.warning(
                "Poller %r: retried payload still undelivered (attempt %d, next in %.0fs): %s",
                spec.name,
                attempts,
                pending["next_retry_at"] - moment,
                error,
            )
        else:
            state.pending = None
            logger.info("Poller %r: previously undelivered payload now delivered", spec.name)
        return run

    def _tick_one(self, spec: PollerSpec, moment: float) -> Optional[PollerRun]:
        state = self._state[spec.name]
        worker = self._workers.get(spec.name)
        if worker is not None and worker.is_alive():
            # Single-flight: a predicate that overran its timeout keeps the slot until it exits,
            # so a slow poll can never be stacked into two concurrent deliveries. The attempt
            # clock still advances — otherwise the predicate stays due and every loop cycle
            # would report the same skip (a 0.25 s spin and a warning line per cycle).
            state.last_attempt = moment
            logger.warning(
                "Poller %r: previous run still alive after %.0fs; skipping this one",
                spec.name,
                spec.timeout_seconds,
            )
            return PollerRun(name=spec.name, outcome=PollerOutcome.SKIPPED, started_at=moment)
        state.last_attempt = moment
        state.runs += 1
        # Persisted BEFORE the side effects: a crash inside the predicate must not make the next
        # tick treat it as never attempted (that is a duplicate delivery, not a retry).
        self._save_state()
        result: dict[str, Any] = {}

        def _body() -> None:
            try:
                result["payload"], result["error"] = self._runner(spec)
            except BaseException as exc:  # health: allow BLE001 -- the thread boundary is the
                # isolation: a predicate that raises is reported through `result` and logged by
                # _log_failure; raising past the worker would kill it silently as a thread exception.
                result["payload"] = ""
                result["error"] = f"{type(exc).__name__}: {exc}"

        # ContextVars do not cross a bare Thread; a predicate reads its profile's secrets/config,
        # so it must inherit the scope `run_supervisor` bound for this home.
        from agent.memory_provider import spawn_context_thread

        worker = spawn_context_thread(_body, name=f"poller-{_slug(spec.name)}")
        self._workers[spec.name] = worker
        started = self._clock()
        worker.start()
        worker.join(timeout=spec.timeout_seconds)
        duration = self._clock() - started
        if worker.is_alive():
            state.consecutive_failures += 1
            state.last_outcome = PollerOutcome.TIMEOUT.value
            state.last_error = f"exceeded {spec.timeout_seconds:.0f}s"
            self._log_failure(spec, state)
            return PollerRun(
                name=spec.name,
                outcome=PollerOutcome.TIMEOUT,
                started_at=started,
                duration=duration,
                error=state.last_error,
            )
        self._workers.pop(spec.name, None)

        payload = str(result.get("payload") or "")
        error = result.get("error")
        if error:
            state.consecutive_failures += 1
            state.last_outcome = PollerOutcome.FAILED.value
            state.last_error = str(error)[:2000]
            self._log_failure(spec, state)
            return PollerRun(
                name=spec.name,
                outcome=PollerOutcome.FAILED,
                started_at=started,
                duration=duration,
                payload_chars=len(payload),
                error=state.last_error,
            )

        state.last_success = self._clock()
        state.consecutive_failures = 0
        state.last_error = None
        text = payload.strip()
        if not text:
            # The 95% case: a poll that found nothing to say. No ledger row, no delivery.
            state.last_outcome = PollerOutcome.QUIET.value
            return PollerRun(
                name=spec.name,
                outcome=PollerOutcome.QUIET,
                started_at=started,
                duration=duration,
            )
        if spec.self_delivering:
            # The script already sent its alert (direct REST post). Delivering its stdout again
            # would double-send; the text stays in the log for the record.
            state.last_outcome = PollerOutcome.DELIVERED.value
            logger.info("Poller %r: self-delivered %d chars", spec.name, len(text))
            return PollerRun(
                name=spec.name,
                outcome=PollerOutcome.DELIVERED,
                started_at=started,
                duration=duration,
                payload_chars=len(text),
            )
        if spec.deliver == "local":
            # ``deliver: local`` is a job whose output was never delivered. Keep the text in the
            # log so an operator can still see what it said.
            state.last_outcome = PollerOutcome.QUIET.value
            logger.info("Poller %r: local output %d chars: %s", spec.name, len(text), text[:400])
            return PollerRun(
                name=spec.name,
                outcome=PollerOutcome.QUIET,
                started_at=started,
                duration=duration,
                payload_chars=len(text),
            )
        if self._deliver is None:
            # No delivery seam (an ops dry run, or a supervisor outside a gateway). The payload is
            # REPORTED and dropped — never parked as pending, because a later tick with a real
            # seam would then send an alert from a run that deliberately did not deliver.
            state.last_outcome = PollerOutcome.UNDELIVERED.value
            state.last_error = "no delivery callable (dry run or supervisor running without a gateway)"
            logger.warning("Poller %r: %s; payload of %d chars dropped", spec.name, state.last_error, len(text))
            return PollerRun(
                name=spec.name,
                outcome=PollerOutcome.UNDELIVERED,
                started_at=started,
                duration=duration,
                payload_chars=len(text),
                error=state.last_error,
            )

        delivery_error = self._deliver(spec, payload)
        if delivery_error:
            state.last_outcome = PollerOutcome.UNDELIVERED.value
            state.last_error = f"delivery failed: {delivery_error}"[:2000]
            state.pending = self._pending(spec, text)
            logger.error("Poller %r: payload could not be delivered: %s", spec.name, delivery_error)
            return PollerRun(
                name=spec.name,
                outcome=PollerOutcome.UNDELIVERED,
                started_at=started,
                duration=duration,
                payload_chars=len(text),
                error=state.last_error,
            )
        state.pending = None
        state.last_outcome = PollerOutcome.DELIVERED.value
        logger.info("Poller %r: delivered %d chars", spec.name, len(text))
        return PollerRun(
            name=spec.name,
            outcome=PollerOutcome.DELIVERED,
            started_at=started,
            duration=duration,
            payload_chars=len(text),
        )

    def _pending(self, spec: PollerSpec, text: str) -> dict[str, Any]:
        if len(text) > MAX_PENDING_PAYLOAD_CHARS:
            # Bounded state file: a truncated alert still says which predicate fired and where to
            # look, and the next evaluation carries the full text again.
            text = text[:MAX_PENDING_PAYLOAD_CHARS] + "\n… (truncated in supervisor state)"
        return {
            "payload": text,
            "deliver": spec.deliver,
            "created_at": self._clock(),
            "job_id": spec.legacy_job_id,
            "retry_attempts": 0,
            # The failure that created this payload was itself an attempt: wait one base delay
            # before retrying, never on the very next loop cycle.
            "next_retry_at": self._clock() + PENDING_RETRY_BASE_SECONDS,
        }

    def _log_failure(self, spec: PollerSpec, state: PredicateState) -> None:
        detail = state.last_error or "unknown error"
        if state.consecutive_failures <= 1 or state.consecutive_failures % 12 == 0:
            logger.error(
                "Poller %r failed (%d in a row): %s",
                spec.name,
                state.consecutive_failures,
                detail,
            )
        else:
            logger.warning(
                "Poller %r failed again (%d in a row): %s",
                spec.name,
                state.consecutive_failures,
                detail,
            )

    # -- observability ----------------------------------------------------

    def status(self, now: Optional[float] = None) -> dict[str, Any]:
        moment = self._clock() if now is None else now
        predicates = {}
        for spec in self._specs:
            state = self._state[spec.name]
            overdue = None
            if state.last_attempt is not None:
                overdue = max(0.0, moment - state.last_attempt - spec.interval_seconds)
            predicates[spec.name] = {
                **state.to_dict(),
                "interval_seconds": spec.interval_seconds,
                "legacy_job_id": spec.legacy_job_id,
                "script": str(spec.script),
                "self_delivering": spec.self_delivering,
                "deliver": spec.deliver,
                "overdue_seconds": overdue,
            }
        return {"state_path": str(self._state_path), "predicates": predicates}


# ---------------------------------------------------------------------------
# Delivery seam + the loop that ties a supervisor to a home and a gateway
# ---------------------------------------------------------------------------


def gateway_delivery(adapters, loop) -> Callable[[PollerSpec, str], Optional[str]]:
    """``_deliver_result`` from the live gateway: the same seam a ``no_agent`` job uses."""

    def _deliver(spec: PollerSpec, payload: str) -> Optional[str]:
        from cron.scheduler_delivery import _deliver_result

        return _deliver_result(spec.job_shape(), payload, adapters=adapters, loop=loop)

    return _deliver


def adapters_for_profile(
    profile_name: Optional[str], profile_adapters: Any, default: Any
) -> Any:
    """The live adapters of the profile a predicate belongs to.

    Under multiplex, ``runner.adapters`` holds the LAUNCH profile's adapters; delivering a
    secondary profile's alert through them is the documented cross-profile leak
    (``gateway/AGENTS.md`` § Profile scope). ``profile_adapters`` is the gateway's served-profile
    map, so an entry that EXISTS wins even when empty — an empty dict means "this profile has no
    live adapter", and the standalone HTTP path is then the correct route (exactly what the cron
    ticker's own ``tick_adapters`` does).
    """
    if profile_name and isinstance(profile_adapters, dict) and profile_name in profile_adapters:
        return profile_adapters[profile_name]
    return default


def _load_config() -> Any:
    from cron.scheduler import load_config

    return load_config()


class HomeSupervisors:
    """Per-home supervisors, rebuilt when that home's config file changes."""

    def __init__(
        self,
        *,
        deliver_for_home: Optional[
            Callable[[Path, Optional[str]], Optional[Callable[[PollerSpec, str], Optional[str]]]]
        ] = None,
    ) -> None:
        self._supervisors: dict[Path, tuple[Any, PollerSupervisor]] = {}
        self._disabled: dict[Path, tuple[Any, str]] = {}
        self._deliver_for_home = deliver_for_home

    def get(self, home: Path, *, profile_name: Optional[str] = None) -> Optional[PollerSupervisor]:
        """The supervisor for ``home``, or None when the home does not enable it.

        ``None`` is a verdict, not an error: the loop simply does not tick that home. A
        configured-but-broken block is logged once per distinct message so a typo cannot fill
        the log every five seconds.
        """
        home = Path(home)
        # The sanctioned config seam (scripts/check config-readers): a direct stat() of
        # config.yaml bypasses the backend and its version/cache invariants.
        from hermes_cli.config_backend import config_cache_version_or_none

        try:
            stamp = config_cache_version_or_none(home / "config.yaml")
            cached = self._supervisors.get(home)
            if cached is not None and cached[0] == stamp:
                return cached[1]
            block = supervisor_config(_load_config())
            if not supervisor_enabled(block):
                self._disable(home, stamp, "disabled in config")
                return None
            specs = specs_from_config(block, home=home)
        except (PollerConfigError, ConfigBackendUnavailable) as exc:
            # ConfigBackendUnavailable is a SystemExit on purpose; a config-plane outage must
            # leave this home unserved (logged, retried next cycle), never kill the supervisor
            # thread or abort gateway boot.
            self._disable(home, None, str(exc) or type(exc).__name__)
            return None
        self._disabled.pop(home, None)
        deliver = self._deliver_for_home(home, profile_name) if self._deliver_for_home else None
        supervisor = PollerSupervisor(
            specs,
            state_path=home / "cron" / STATE_FILENAME,
            deliver=deliver,
        )
        self._supervisors[home] = (stamp, supervisor)
        logger.info(
            "Poller supervisor active for %s: %s",
            home,
            ", ".join(f"{spec.name}/{spec.interval_seconds:.0f}s" for spec in specs),
        )
        return supervisor

    def _disable(self, home: Path, stamp: Any, reason: str) -> None:
        self._supervisors.pop(home, None)
        previous = self._disabled.get(home)
        if previous is not None and previous[0] == stamp:
            return
        self._disabled[home] = (stamp, reason)
        if reason == "disabled in config":
            logger.debug("Poller supervisor not enabled for %s", home)
        else:
            logger.error("cron.%s unusable for %s: %s", CONFIG_KEY, home, reason)


def _profile_helpers():
    from cron.scheduler_provider import (
        _existing_profile_homes,
        _profile_cron_scope,
        _profile_entry,
    )

    return _existing_profile_homes, _profile_cron_scope, _profile_entry


def run_supervisor(
    stop_event: threading.Event,
    *,
    profile_homes: Optional[Callable[[], list]] = None,
    profile_gate: Optional[Callable[[str, Path], bool]] = None,
    adapters=None,
    profile_adapters=None,
    loop=None,
    supervisors: Optional[HomeSupervisors] = None,
) -> None:
    """Loop body: one thread for every served home, each tick inside its profile scope.

    One thread, homes visited sequentially — the same shape as the cron ticker
    (``scheduler_provider._start_multiplex``) and for the same reason: module-level state (secret
    scope, env, the state-file cache) must not be raced between homes by concurrent threads.
    """
    existing_homes, cron_scope, profile_entry = _profile_helpers()
    holder = supervisors or HomeSupervisors(
        deliver_for_home=lambda home, name: gateway_delivery(
            adapters_for_profile(name, profile_adapters, adapters), loop
        )
    )
    poll = DEFAULT_POLL_SECONDS
    while not stop_event.is_set():
        next_wait = poll
        try:
            source = profile_homes if profile_homes is not None else _single_home_entries
            entries = [profile_entry(entry) for entry in existing_homes(source)]
            if profile_gate is not None:
                entries = [
                    (name, home) for name, home in entries if profile_gate(name, home)
                ]
            for profile_name, home in entries:
                with cron_scope(home):
                    supervisor = holder.get(Path(home), profile_name=profile_name)
                    if supervisor is None:
                        continue
                    try:
                        supervisor.tick()
                    except (Exception, ConfigBackendUnavailable) as exc:
                        logger.error(
                            "Poller supervisor tick failed for %s: %s", home, exc, exc_info=True
                        )
                    wait = supervisor.next_due_in()
                    if wait is not None:
                        next_wait = min(next_wait, max(0.0, wait))
        except (Exception, ConfigBackendUnavailable) as exc:
            logger.error("Poller supervisor enumeration failed: %s", exc, exc_info=True)
        stop_event.wait(max(0.25, min(poll, next_wait)))


def _single_home_entries() -> list:
    from hermes_constants import get_hermes_home

    return [(None, get_hermes_home())]


def build_thread(
    stop_event: threading.Event,
    *,
    profile_homes: Optional[Callable[[], list]] = None,
    profile_adapters=None,
    adapters=None,
    loop=None,
    **kwargs,
) -> Optional[threading.Thread]:
    """Build the supervisor thread for the homes that enable it; None when none do.

    Returns an *unstarted* thread. Gateway boot registers it with
    ``process_ownership.start_writer`` — which starts it — so a partial startup cannot forget a
    live writer. Starting it here as well would raise ``threads can only be started once`` while
    the gateway boots (the defect this contract exists to prevent).

    Called once from gateway boot. A home that turns the flag on later needs a restart — the same
    contract every other boot-time ``cron.*`` setting has.
    """
    existing_homes, cron_scope, profile_entry = _profile_helpers()
    source = profile_homes if profile_homes is not None else _single_home_entries
    try:
        entries = [profile_entry(entry) for entry in existing_homes(source)]
    except Exception as exc:
        logger.warning(
            "Poller supervisor not started: cannot enumerate profiles: %s", exc, exc_info=True
        )
        return None
    enabled = []
    for _name, home in entries:
        try:
            with cron_scope(home):
                if supervisor_enabled(supervisor_config(_load_config())):
                    enabled.append(Path(home))
        except (Exception, ConfigBackendUnavailable) as exc:
            logger.warning(
                "Poller supervisor: config read failed for %s: %s", home, exc, exc_info=True
            )
    if not enabled:
        return None
    logger.info(
        "Poller supervisor thread built for %d home(s): %s", len(enabled), enabled
    )
    from agent.memory_provider import spawn_context_thread

    return spawn_context_thread(
        run_supervisor,
        args=(stop_event,),
        kwargs={
            "profile_homes": profile_homes,
            "profile_adapters": profile_adapters,
            "adapters": adapters,
            "loop": loop,
            **kwargs,
        },
        name="cron-poller-supervisor",
    )


# ---------------------------------------------------------------------------
# CLI (ops + measurement): python -m cron.poller_supervisor --home X --once
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate configured cron poller predicates in one process."
    )
    parser.add_argument("--home", default=None, help="HERMES_HOME to supervise")
    parser.add_argument(
        "--once", action="store_true", help="evaluate every predicate once, ignore intervals"
    )
    parser.add_argument(
        "--status", action="store_true", help="print persisted per-predicate state and exit"
    )
    parser.add_argument(
        "--no-deliver", action="store_true", help="evaluate but never deliver (dry run)"
    )
    parser.add_argument("--loop", action="store_true", help="run until interrupted")
    args = parser.parse_args(argv)

    if args.home:
        os.environ["HERMES_HOME"] = str(args.home)
    from hermes_constants import get_hermes_home

    home = Path(get_hermes_home())
    try:
        specs = specs_from_config(supervisor_config(_load_config()) or {}, home=home)
    except (PollerConfigError, ConfigBackendUnavailable) as exc:
        print(f"poller-supervisor: {exc}", file=sys.stderr)
        return 2
    supervisor = PollerSupervisor(
        specs,
        state_path=home / "cron" / STATE_FILENAME,
        deliver=None if args.no_deliver else gateway_delivery(None, None),
    )
    if args.status:
        print(json.dumps(supervisor.status(), indent=2, sort_keys=True))
        return 0
    if args.once:
        runs = supervisor.tick(force=True)
        print(json.dumps([run.to_dict() for run in runs], indent=2))
        failed = (PollerOutcome.FAILED, PollerOutcome.TIMEOUT)
        return 0 if all(run.outcome not in failed for run in runs) else 1
    if not args.loop:
        parser.error("one of --once, --status or --loop is required")
    try:
        while True:
            for run in supervisor.tick():
                print(json.dumps(run.to_dict()), flush=True)
            wait = supervisor.next_due_in()
            time.sleep(max(0.25, min(poll_seconds(supervisor_config(_load_config())), wait or 5.0)))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
