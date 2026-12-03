# Verification — t_8781e723 framework fixes (D1 probe classification, D2 card shape, D3 live-run guard)

Card: `t_28cdca1b` (independent verification; this worker does not fix).
Verified tree: `verify/t_8781e723` @ `3710d0fb51` — the three fix branches merged into
`a9ca1e4dd3` (the common base; also `carry/v0.23.5-lane` tip). Merge-only worktree; the
deploy checkout was never checked out, committed, stashed or reset.

**Overall verdict: PASS (D1 pass-with-nits, D2 pass, D3 pass-with-nits).**
All 58 defect tests and 251 surrounding tests pass on the merged tree; every acceptance
bullet was re-checked by execution against an isolated board, not just read from the
implementers' summaries. Nits are non-blocking and listed per defect.

---

## 0. Preflight

| Check | Result |
|---|---|
| `git -C /home/juozas/.hermes/hermes-agent rev-parse --abbrev-ref HEAD` | `carry/v0.23.6-lane` — **not** the card body's literal `carry/v0.23.5-lane` |
| `git -C /home/juozas/.hermes/hermes-agent status --porcelain` | empty (0 lines) |
| `git branch --list 'fix/t_8781e723-*'` | all three present: `-d1-probe`, `-d2-decomposer`, `-d3-schedule` |
| merge-base of each fix branch with `carry/v0.23.5-lane` | all `a9ca1e4dd3` |
| `a9ca1e4dd3` ancestor of `carry/v0.23.6-lane`? | **no** (`54ebdab0ea` is a replayed v0.23.6 lane) |

Lane drift note: the body's `v0.23.5` literal is stale — the deploy lane advanced to
`carry/v0.23.6-lane` after the card was written (same drift the D3 review recorded). The
preflight *intent* holds: newest `carry/*` lane, empty porcelain. Because `a9ca1e4dd3` is not
an ancestor of `v0.23.6-lane`, merging the fixes into a v0.23.6 worktree would be a cross-lane
replay, not verification; I therefore merged them on their own common base, exactly as the
card's fallback command prescribes.

Workspace: the dispatcher's worktree (`.worktrees/t_28cdca1b`) was half-materialised by the
timed-out attempt 1 (every file staged-deleted). I repaired it in place
(`git checkout -f -b verify/t_8781e723 a9ca1e4dd3`), removed the 833 leftover untracked
v0.23.6 files (present at `54ebdab0ea`, absent at the base), and verified a clean tree before
merging.

## 1. Merges (into `verify/t_8781e723` only; fix branches untouched)

| Order | Merge commit | Branch | Conflicts |
|---|---|---|---|
| 1 | `713dbd4779` | `fix/t_8781e723-d1-probe` | none |
| 2 | `f9ff337263` | `fix/t_8781e723-d2-decomposer` | 4 hunks — `hermes_cli/kanban_db_dispatch.py` (3), `website/docs/user-guide/features/kanban.md` (1) |
| 3 | `3710d0fb51` | `fix/t_8781e723-d3-schedule` | none (auto-merge) |

Conflict resolution (semantic union — no fix code was rewritten, only composed):

- `kanban_db_dispatch.py:143-157` — `DispatchResult.deploy_tree_refused` docstring: kept D1's
  transient/persistent wording, re-attached D2's `card_shape_blocked` field docstring.
- `kanban_db_dispatch.py:1919-1926` — `_record_task_failure` run metadata: kept **both**
  `event_payload_extra` (D1) and `card_shape` (D2) keys.
- `kanban_db_dispatch.py:2556-2665` — kept both new helper blocks:
  `_apply_deploy_tree_verdict` (D1) **and** `_block_card_shape_spawn_failure` +
  `_resolve_claimed_workspace` (D2).
- `kanban_db_dispatch.py:2757-2766` — call site: kept D2's `if resolved is None: return False`
  + `workspace, resolved_branch_name = resolved`, then D1's
  `deploy_tree_assessment` → `_apply_deploy_tree_verdict` and
  `result.deploy_tree_refused.append(...)`; returns `False` on refusal.
- docs `kanban.md` event table: one `spawn_failed` row carrying both the deploy-tree probe
  evidence and the `card_shape: true` sentence, plus the `deploy_tree_refused` row.

Post-merge: `python3 -m py_compile` clean on all 8 changed modules; merge graph has no
unintended fast-forwards (each fix is an explicit merge commit).

## 2. Tests (project canonical runner `scripts/run_tests.sh`, `HERMES_PYTHON` = the repo venv)

| Command (from worktree root) | Result |
|---|---|
| `scripts/run_tests.sh tests/hermes_cli/test_kanban_deploy_tree_precondition.py -q` | **26 passed, 0 failed** (166.9 s) |
| `scripts/run_tests.sh tests/hermes_cli/test_kanban_card_shape_spawn.py tests/hermes_cli/test_kanban_decompose.py -q` | **19 passed, 0 failed** (69.6 s) — 4 card-shape + 15 decomposer |
| `scripts/run_tests.sh tests/hermes_cli/test_kanban_live_run_guard.py -q` | **13 passed, 0 failed** (28.5 s) |
| 12-file surrounding suite: `test_kanban_blocked_sticky.py test_kanban_block_kinds.py test_kanban_lifecycle_hooks.py test_kanban_promote.py test_kanban_review_lifecycle_complete.py test_kanban_complete_live_claim_guard.py test_kanban_failure_class.py test_kanban_infra_booking.py test_kanban_clean_exit_verdict.py test_kanban_infrastructure_class.py test_kanban_db.py tests/tools/test_kanban_tools.py` | **251 passed, 0 failed, 1 skipped** (266.9 s) |

No flakes, no retries reported. (Full log: `regression-run.log` in the scout scratch dir.)

## 3. Independent execution (not the implementers' tests)

Each probe was run against the merged tree with an **isolated board**
(`HERMES_KANBAN_HOME` + `HERMES_KANBAN_DB` + `HERMES_KANBAN_WORKSPACES_ROOT` pinned under a
temp dir, `HERMES_DELEGATED_CHILD_CONTEXT` unset) and a throwaway git repo standing in for the
deploy checkout.

### D1 — probe classification (`probe_d1.py`) — 10/10 checks

- transient git failure (all attempts raise `TimeoutExpired`) → `transient=True`,
  reason `deploy-tree-unreadable … attempts=3`, bounded at exactly **3 attempts**;
  `event_payload()` carries `probe`, `probe_attempts`, `probe_exit_code`, `probe_stderr`
  (stderr = `TimeoutExpired: Command 'git' timed out after 5 seconds`).
- existing-but-not-git dir → persistent `deploy-tree-not-a-repo root=…`
- `feature/x` branch → persistent `deploy-tree-off-lane branch=feature/x head=…`
- one untracked file → persistent `deploy-tree-dirty files=1`
- clean `carry/*` repo → no refusal (`reason=None`)
- absent deploy root → guard inert (`None`)

### D1+D2 composed through the real dispatcher (`probe_merged.py`) — 15/15 checks

- **A** bare `worktree` card + board `default_workdir` + clean tree → spawns at
  `<repo>/.worktrees/<id>`, exactly one `workspace_default_workdir_fallback` event naming the
  board/default_workdir/workspace.
- **B** same card, deploy tree dirty → not spawned; `deploy_tree_refused` with
  `deploy-tree-dirty`; card `blocked/needs_input`; `consecutive_failures=0`; the fallback event
  is recorded **before** the refusal (the two fixes compose); run closed
  `spawn_failed` with `infrastructure: true`.
- **C** same card, probe transient (git raises `TimeoutExpired`) → not spawned; card returns
  to **`ready`** (never `needs_input`); `consecutive_failures=0`; `deploy_tree_refused` carries
  `transient: true, probe_attempts: 3`; run closed `spawn_failed`/`infrastructure`.

### D2 — card-shape path (`probe_d2.py`) — 8/8 checks

Bare `worktree`, no board anchor, `failure_limit=1` (the old path tripped `gave_up` here):
no spawn; `card_shape_blocked` bucket; card `blocked/needs_input`; `consecutive_failures=0`;
reason carries `Set a board default workdir`; **zero `gave_up` events**; run stamped
`card_shape: true` and **no** `infrastructure` key.

### D3 — live-run fence (`probe_d3.py`) — 13/13 checks

- live pid + fresh heartbeat → `schedule`, `block`, `unblock` all raise
  `LiveRunStrandedError` naming card/run/pid; card status + `current_run_id` untouched; no
  misleading `blocked` event/comment.
- `schedule(force=True)` lands and records **exactly one** `live_run_forced` (`action=schedule`).
- heartbeat older than `DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS` → `schedule` allowed.
- dead pid (999999) → `schedule` allowed.
- stranded shape (closed run, live pid) → `schedule` refused with
  “run N was closed but worker pid P is still running”; `inconsistent_live_runs` lists it;
  `clear_stranded_run` acknowledges it and the report then omits it.

## 4. Acceptance bullets, item by item

### D1 — PASS (with nits)

- Transient probe failures are retried a **bounded** number of times (3 × 5 s timeout +
  0.5/1.0 s backoff) and finally booked **infrastructure / retry-ready**:
  `kanban_db_deploy_tree.py:141-180` (`_probe_git`), `:336-341` (`_transient_verdict`),
  `kanban_db_dispatch.py:2556-2589` (`_apply_deploy_tree_verdict`), `:1880-1931`
  (`_record_task_failure`: `budget_exempt`, `retry_status`, `infrastructure`).
- `needs_input` is **unreachable** from a transient probe: `_apply_deploy_tree_verdict` returns
  before `block_task` when `deploy.transient` (`kanban_db_dispatch.py:2574-2583`); the only
  `needs_input` call in the probe path is the persistent branch (`:2586`).
- Exit code + stderr in the event payload: `DeployTreeAssessment.event_payload()`
  (`kanban_db_deploy_tree.py:315-324`) → `deploy_tree_refused` event and
  `spawn_failed` run metadata (`kanban_db_dispatch.py:1923-1924`).
- Persistent cases still refused and **distinctly named**: `deploy-tree-not-a-repo`
  (`:367-378`), `deploy-tree-off-lane branch=… head=…` (`:393-398`),
  `deploy-tree-dirty files=N` (`:406-408`).
- **Nit D1-a (wording):** an *absent* deploy root keeps the guard inert
  (`deploy_tree_root → None`, `:198-221`) — so a literally "missing repo" is not refused;
  only an *existing directory that is not a git worktree* is refused as `not-a-repo`.
  This is the documented, unchanged-from-base design (a host with no checkout must not wedge
  the board), but the card's bullet says "missing repo … still refused", so the distinction
  should be read as "missing git repo at an existing path".
- **Nit D1-b:** the two structural probes (`--is-inside-work-tree`, `--show-toplevel`) do not
  pass `retry_exit_codes=True` (`:364`, `:371`), so a non-zero exit there is classified
  persistent `not-a-repo` rather than transient. Acceptable (a structural `rev-parse` failure
  is a persistent tree state; timeouts/OSErrors on those probes are still transient), but it
  is the one exit-code shape not retried.

### D2 — PASS

- The decomposer cannot emit `workspace_kind=worktree` with no resolvable path: emission gate
  `_validate_emitted_children` rejects `worktree`/`dir` without a path, non-absolute paths and
  invalid kinds (`kanban_decompose.py:506-530`); `_apply_fanout` aborts fan-out and comments
  `Decomposer emission rejected: …` on the root (`:554-560`). A child that asks for a worktree
  with no anchor is declined and keeps the root's kind (`:472-490`).
- Dispatcher falls back to the board `default_workdir` **and records it**:
  `_resolve_claimed_workspace` builds the fallback payload and appends
  `workspace_default_workdir_fallback {board, default_workdir, workspace}`
  (`kanban_db_dispatch.py:2622-2665`); resolver `kanban_db_workspace.py:741-770`.
- A card-shape spawn error blocks with the remedy and **never** spends the retry budget:
  `_block_card_shape_spawn_failure` (`:2592-2629`) records `card_shape: true` via
  `_record_task_failure` (budget-exempt, `:1880`, `:1902`) and blocks `needs_input` with the
  resolver's own message; `gave_up` is unreachable on that branch.
- **Nit D2-a:** a child that *inherits* the root's bare `worktree` kind is not seen by the
  emission gate (it only validates explicit `workspace_kind` keys), but dispatch's
  fallback/block path covers it, so no unspawnable card results.

### D3 — PASS (with nits)

- `schedule`/`block` refuse while a live pid + fresh heartbeat exists:
  `kanban_db_live_run.fence_live_run` (`kanban_db_live_run.py:212-241`), called from
  `schedule_task` (`kanban_db.py:4258`), `block_task` (`:3269`), `unblock_task` (`:3653`),
  `promote_task` (`:3600`), and CLI pre-fences (`kanban.py:1062, 1083, 1142`).
- Dead/stale runs still re-schedule: `live_run` requires an open run, a fingerprint-live pid
  and a fresh heartbeat (or the fresh-fork window) (`:109-166`); confirmed by execution.
- Pre-existing inconsistent cards are listed: `inconsistent_live_runs` (`:264-332`),
  surfaced as `hermes kanban inconsistencies [--clear]` (`kanban.py:1094-1125`,
  `kanban_parser.py:277`); `clear_stranded_run` writes a `stranded_run_cleared` audit event
  (`:335-369`).
- `complete`/`request_review` keep the sibling `LiveClaimError` fence
  (`kanban_db.py:2721`, `:3390`).
- **Nit D3-a:** `delete_task` (`kanban_db.py:4236`) hard-deletes without a live-run fence or
  worker termination. It has **no in-tree caller** (`grep` over `hermes_cli/`, `tools/`,
  `gateway/`), so it is not reachable from a surface today; candidate follow-up if it is ever
  wired. `archive_task` is safe (it terminates the worker).
- **Nit D3-b:** the dashboard block/scheduled handlers pass no `force`, so a live card now
  returns a safe refusal with no force affordance on that surface; the CLI `--force` is the
  override (same observation the D3 review recorded).

## 5. Regression sanity checks (step 4)

- **Probe failure surfacing as `needs_input`:** none. The only `needs_input` calls in the probe
  path are the persistent branches of `_apply_deploy_tree_verdict` (`kanban_db_dispatch.py:2586`)
  and `_block_card_shape_spawn_failure` (`:2619`); a transient assessment returns before both.
- **`gave_up` on a shape error:** none. `_record_task_failure` sets
  `budget_exempt = infrastructure or card_shape` (`:1880`) and the trip branch (`:1902`) is
  unreachable for either flag; verified by execution (`probe_d2.py`, zero `gave_up`).
- **Transitions bypassing the live-run guard:** `block`, `schedule`, `unblock`, `promote`,
  `complete`, `request_review` are all fenced; `reclaim_task` is the documented operator escape
  (its own message tells the operator to use it); `archive_task`/`reopen` terminate the worker
  they displace; `delete_task` is unfenced but unreferenced in-tree (Nit D3-a). No reachable
  bypass found.

## 6. Incident disclosure — verification probe hit the live board (repaired)

While building the composed D1+D2 probe I assumed `HERMES_HOME` scoped the board. It does not:
`kanban_home()` reads `HERMES_KANBAN_HOME` / `get_default_hermes_root()`
(`kanban_db.py:436-444`), deliberately shared across profiles. The probe therefore ran its
dispatcher tick on the **live** `~/.hermes/kanban.db`:

- claimed 5 live `ready` cards (`t_4e38fcf3`, `t_f57ac9df`, `t_fe6c01b5`, `t_6b50cf84`,
  `t_ffce78ac`) with `claim_lock=Visoriu27:2199021`, `worker_pid=NULL` (the probe's spawn fn
  never spawned a worker) and opened runs 4055-4059;
- created 3 throwaway cards (`t_c47816f0`/A, `t_afc2592e`/B, `t_4d89004a`/C);
- overwrote the `default` board's `default_workdir` with the probe's temp repo.

No other live card was touched (the full event window was enumerated). Repaired immediately,
with exact preconditions and audited writes: each of the 5 runs was closed `reclaimed`, each
card restored to `ready` with its claim cleared and `consecutive_failures` **untouched**
(0/1/1/1/0 preserved) plus a `reclaimed {manual: true, probe_artifact: true, reason}` event;
the 3 probe cards were hard-deleted with their related rows; `default_workdir` restored to
`null` (its pre-probe value — the file's `created_at` was preserved and all sibling boards
carry `null`). Post-repair verification: 5 cards `ready` with no claim, zero rows carrying the
probe lock, 3 cards gone, `board.json` `default_workdir: null`. The probe was then re-run with
`HERMES_KANBAN_HOME`/`HERMES_KANBAN_DB` pinned and reported its DB path
(`…/merged-probe-…/kanban_home/kanban.db`) — that isolated run is the evidence quoted in §3.

This is a defect in my probe harness, not in any of the three fixes; it is disclosed here and
on the card for the audit trail.

## 7. Verdict

| Defect | Verdict | Basis |
|---|---|---|
| D1 probe classification | **PASS (2 non-blocking nits)** | 26 tests + 10/10 independent classification checks + composed dispatcher probe (transient → ready, persistent → needs_input, evidence on events) |
| D2 decomposer/dispatcher card shape | **PASS (1 non-blocking nit)** | 19 tests + 8/8 independent card-shape checks + fallback event recorded |
| D3 schedule/live-run guard | **PASS (2 non-blocking nits)** | 13 tests + 13/13 independent fence checks + 251-test surrounding suite |

Combined tree: `verify/t_8781e723` @ `3710d0fb51` (3 merge commits over `a9ca1e4dd3`), clean,
not pushed. Fix branches were not modified.
