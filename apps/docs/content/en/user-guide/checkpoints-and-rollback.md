---
sidebar_position: 8
sidebar_label: "Checkpoints & Rollback"
title: "Checkpoints and /rollback"
description: "Filesystem safety nets for destructive operations using shadow git repos and automatic snapshots"
---

# Checkpoints and `/rollback`

Hermes Agent can automatically snapshot your project before **destructive operations** and restore it with a single command. Checkpoints are **opt-in** as of v2 — most users never use `/rollback`, and the shadow-store storage is non-trivial over time, so the default is off.

Enable checkpoints per-session with `--checkpoints`:

```bash
hermes chat --checkpoints
```

Or enable globally in `~/.hermes/config.yaml`:

```yaml
checkpoints:
  enabled: true
```

This safety net is powered by an internal **Checkpoint Manager** that keeps a single shared shadow git repository under `~/.hermes/checkpoints/store/` — your real project `.git` is never touched. Every project the agent works in shares the same store, so git's content-addressable object DB deduplicates across projects and across turns.

## What Triggers a Checkpoint

Checkpoints are taken automatically before:

- **File tools** — `write_file` and `patch`
- **Destructive terminal commands** — `rm`, `rmdir`, `cp`, `install`, `mv`, `sed -i`, `truncate`, `dd`, `shred`, output redirects (`>`), and `git reset`/`clean`/`checkout`

The agent creates **at most one checkpoint per directory per turn**, so long-running sessions don't spam snapshots.

## Quick Reference

In-session slash commands:

| Command | Description |
|---------|-------------|
| `/rollback` | List all checkpoints with change stats |
| `/rollback <N>` | Restore to checkpoint N, keeping your hand-edits (also undoes last chat turn) |
| `/rollback <N> --all` | Full restore — overwrites your hand-edits too |
| `/rollback diff <N>` | Preview diff between checkpoint N and current state |
| `/rollback <N> <file>` | Restore a single file from checkpoint N |

CLI for inspecting and managing the store outside a session:

| Command | Description |
|---------|-------------|
| `hermes checkpoints` | Show total size, project count, per-project breakdown |
| `hermes checkpoints status` | Same as bare `checkpoints` |
| `hermes checkpoints list` | Alias for `status` |
| `hermes checkpoints prune` | Force a sweep: delete orphans/stale, GC, enforce size cap |
| `hermes checkpoints clear` | Nuke the entire checkpoint base (asks first) |
| `hermes checkpoints clear-legacy` | Delete only the `legacy-*` archives from v1 migration |

## How Checkpoints Work

At a high level:

- Hermes detects when tools are about to **modify files** in your working tree.
- Once per conversation turn (per directory), it:
  - Resolves a reasonable project root for the file.
  - Initialises or reuses the **single shared shadow store** at `~/.hermes/checkpoints/store/`.
  - Stages into a per-project index, builds a tree, and commits to a per-project ref (`refs/hermes/<project-hash>`).
- These per-project refs form a checkpoint history that you can inspect and restore via `/rollback`.

```mermaid
flowchart LR
  user["User command\n(hermes, gateway)"]
  agent["AIAgent\n(run_agent.py)"]
  tools["File & terminal tools"]
  cpMgr["CheckpointManager"]
  store["Shared shadow store\n~/.hermes/checkpoints/store/"]

  user --> agent
  agent -->|"tool call"| tools
  tools -->|"before mutate\nensure_checkpoint()"| cpMgr
  cpMgr -->|"git add/commit-tree/update-ref"| store
  cpMgr -->|"OK / skipped"| tools
  tools -->|"apply changes"| agent
```

## Configuration

Configure in `~/.hermes/config.yaml`:

```yaml
checkpoints:
  enabled: false              # master switch (default: false — opt-in)
  max_snapshots: 20           # max checkpoints per project (enforced via ref rewrite + gc)
  max_total_size_mb: 500      # hard cap on total store size; oldest commits dropped
  max_file_size_mb: 10        # skip any single file larger than this

  # Auto-maintenance (on by default): sweep ~/.hermes/checkpoints/ in the
  # background on the gateway's housekeeping tick (the CLI never runs it)
  # and delete project entries whose last_touch is
  # older than retention_days. Runs at most once per min_interval_hours,
  # tracked via a .last_prune marker. It never blocks gateway
  # startup: the `git gc` that reclaims space can take tens of seconds on a
  # large store. This sweep never deletes "orphan" entries (working directory
  # not found) — a missing workdir is ambiguous (deleted project vs. an
  # unmounted external volume / network share / VPN not yet up), so orphan
  # cleanup is only ever done via the explicit `hermes checkpoints prune`
  # command below, with a confirmation prompt.
  auto_prune: true
  retention_days: 7
  min_interval_hours: 24
```

To disable everything:

```yaml
checkpoints:
  enabled: false
  auto_prune: false
```

When `enabled: false`, the Checkpoint Manager is a no-op and never attempts git operations. When `auto_prune: false`, the store grows until you run `hermes checkpoints prune` manually.

## Listing Checkpoints

From a CLI session:

```
/rollback
```

Hermes responds with a formatted list showing change statistics:

```text
📸 Checkpoints for /path/to/project:

  1. 4270a8c  2026-03-16 04:36  before patch  (1 file, +1/-0)
  2. eaf4c1f  2026-03-16 04:35  before write_file
  3. b3f9d2e  2026-03-16 04:34  before terminal: sed -i s/old/new/ config.py  (1 file, +1/-1)

  /rollback <N>             restore to checkpoint N (keeps your hand-edits)
  /rollback <N> --all       full restore, overwriting your hand-edits too
  /rollback diff <N>        preview changes since checkpoint N
  /rollback <N> <file>      restore a single file from checkpoint N
```

## Inspecting the Store from the Shell

```bash
hermes checkpoints
```

Sample output:

```text
Checkpoint base: /home/you/.hermes/checkpoints
Total size:      142.3 MB
  store/         138.1 MB
  legacy-*       4.2 MB
Projects:        12

  WORKDIR                                                       COMMITS    LAST TOUCH  STATE
  /home/you/code/hermes-agent                                        20       2h ago  live
  /home/you/code/experiments/rl-runner                                8       1d ago  live
  /home/you/code/old-prototype                                        3       9d ago  orphan
  ...

Legacy archives (1):
  legacy-20260506-050616                           4.2 MB

Clear with: hermes checkpoints clear-legacy
```

Force a full sweep (ignores the 24h idempotency marker):

```bash
hermes checkpoints prune --retention-days 3 --max-size-mb 200
```

## Previewing Changes with `/rollback diff`

Before committing to a restore, preview what has changed since a checkpoint:

```
/rollback diff 1
```

This shows a git diff stat summary followed by the actual diff.

## Restoring with `/rollback`

```
/rollback 1
```

Behind the scenes, Hermes:

1. Verifies the target commit exists in the shadow store.
2. Takes a **pre-rollback snapshot** of the current state so you can "undo the undo" later.
3. Restores tracked files in your working directory — **preserving your hand-edits** (see below).
4. **Undoes the last conversation turn** so the agent's context matches the restored filesystem state.

### User hand-edits are preserved by default

`/rollback <N>` restores only the files Hermes itself changed. Every successful
`write_file` / `patch` records the file's content hash in an **agent-write
ledger**; at restore time, any file whose current contents no longer match what
Hermes last wrote (you edited it afterwards, or Hermes never touched it) is
**skipped** instead of overwritten, and listed in the output:

```
✅ Restored to checkpoint a1b2c3d4: before write_file
↷ Kept your hand-edits: src/config.py, notes.md
Use /rollback <N> --all to restore those too.
```

To force the classic full restore that reverts everything — including your own
edits — add `--all`:

```
/rollback 1 --all
```

If the ledger is empty (a store created before this feature, or Hermes hasn't
written any files in the project yet), `/rollback` falls back to the full
restore automatically.

## `/undo` lists the files the undone turns changed

`/undo` only rewinds the conversation; it never touches files. When checkpoints
are on and the undone turns changed files in the project, `/undo` adds one line
naming them and pointing at `/rollback`:

```
/undo
↶ Files changed in the undone turns: app.js, notes.md. Run /rollback to see checkpoints and restore them.
```

The line names no checkpoint: run `/rollback` to see the list and pick the one
to restore (by number or hash). The file list is best effort: it compares the
project with the checkpoint taken around when the undone turns started, and it
only says what changed, not what a restore will bring back. The line itself
writes nothing, and with checkpoints off, or when no undone turn took a
checkpoint, `/undo` prints exactly what it always did. The editor (ACP) and the
gateway chat client do not run `/rollback`, so they print no line.

A whole-tree `/rollback` also undoes the newest remaining chat turn (step 4
above), but only when that turn made the checkpoint or came after it. After
`/undo`, the turns you kept ended before the checkpoint, so they stay. Each
checkpoint records its exact time; for a checkpoint made by an older version,
only the second is known, and a kept turn in that same second is kept too.

## Single-File Restore

Restore just one file from a checkpoint without affecting the rest of the directory:

```
/rollback 1 src/broken_file.py
```

## Safety and Performance Guards

### Nested Git repositories

A checkpoint of a parent directory can store a nested repository as a Git
**gitlink** (a commit reference), not a copy of its files. Recursive capture of
nested repositories is not supported: their uncommitted edits and untracked
files are not recoverable from that parent checkpoint. Checkpoints taken by this
version or later are labelled in `/rollback` listings, for example
`before write_file: app.py [nested git repos not captured: tool]`.

If the selected checkpoint contains gitlinks, a full rollback (including
`--all`) is refused before changing files or creating a pre-rollback snapshot.
Selecting a nested repository, a file below it, or a Git pathspec matching it
also refuses the restore rather than reporting success for uncaptured files.
You can still restore unrelated captured files, for example
`/rollback 1 notes.txt`. Keep separate backups or checkpoints taken directly
from the nested repository's own working directory.

### Container Backends

With a container terminal backend (`docker`, `modal`, `daytona`, `vercel_sandbox`, or a container plugin such as `singularity`), file paths belong to the sandbox rather than the host. Hermes therefore does not take checkpoints or record the agent-write ledger for those paths, and `/rollback` explains the limitation: it still lists existing host checkpoints but refuses diff and restore, on the CLI and in messaging-gateway chats alike; `/diff session` answers with the same reason. The TUI and Desktop behave the same: `/rollback list` still works while `/rollback diff` and `/rollback <N>` are refused with that reason. Local and SSH backends are unaffected. To point `terminal.cwd` at the container-side view of a mounted directory see [`terminal.docker_mount_cwd_to_workspace`](./configuration.mdx).

- **Git availability** — if `git` is not found on `PATH`, checkpoints are transparently disabled.
- **Directory scope** — Hermes skips overly broad directories: root `/`, your home `$HOME`, and every directory that contains your home (such as `/home` or `/Users`). It also never snapshots its own checkpoint store, even when the project is `~/.hermes` itself.
- **Repository size** — directories with more than 50,000 files are skipped. Excluded directories (`node_modules/`, `.venv/`, `build/`, Hermes' own browser profiles and the rest of the exclude list) do not count, so a small project with a large `node_modules` is still checkpointed.
- **Per-file size cap** — files larger than `max_file_size_mb` (default 10 MB) are excluded from the snapshot. Prevents accidentally swallowing datasets, model weights, or generated media.
- **Total store size cap** — when the store exceeds `max_total_size_mb` (default 500 MB), the oldest commit per project is dropped round-robin. Each drop is reclaimed before deciding whether another is necessary. Every project keeps at least one snapshot. A failed Git operation stops pruning and is reported; maintenance never discards more history to compensate for failed reclamation.
- **Real pruning, off the hot path** — `max_snapshots` and the size cap are enforced by rewriting the per-project ref at checkpoint time (cheap); the store is then marked `.gc-pending` and the periodic prune runs `git gc --prune=now` once, so loose objects don't accumulate and a tool call never waits on a full repack.
- **Concurrent operations** — snapshots, restores, diffs and maintenance use one process-shared store lock. An operation reports a busy store rather than running GC over another process's unpublished objects. A restore applies its selected tree before pruning the safety snapshot's history.
- **No-change snapshots** — if there are no changes since the last snapshot, the checkpoint is skipped.
- **Non-fatal errors** — snapshot failures do not block your tools. Pruning failures are logged as warnings; explicit maintenance reports an error count.

## Where Checkpoints Live

```text
~/.hermes/checkpoints/
  ├── store/                 # single shared bare git repo
  │   ├── HEAD, objects/     # git internals (shared across projects)
  │   ├── refs/hermes/<hash> # per-project branch tip
  │   ├── indexes/<hash>     # per-project git index
  │   ├── projects/<hash>.json  # workdir + created_at + last_touch
  │   ├── .gc-pending        # refs rewritten since the last gc; cleared by the next prune
  │   └── info/exclude
  ├── .last_prune            # auto-prune idempotency marker
  └── legacy-<ts>/           # archived pre-v2 per-project shadow repos
```

Each `<hash>` is derived from the absolute path of the working directory. You normally never need to touch these manually — use `hermes checkpoints status` / `prune` / `clear` instead.

The sibling `.checkpoints.lock` coordinates processes and survives a store clear. Do not remove it while Hermes is running.

### Migration from v1

Before the v2 rewrite, each working directory got its own complete shadow git repo directly under `~/.hermes/checkpoints/<hash>/`. That layout couldn't dedup objects across projects and had a documented no-op pruner — the store would grow without bound.

On first v2 run, any pre-v2 shadow repos are moved into `~/.hermes/checkpoints/legacy-<timestamp>/` so the new single-store layout starts clean. Old `/rollback` history is still reachable by manually inspecting the legacy archive with `git`; once you're confident you don't need it, run:

```bash
hermes checkpoints clear-legacy
```

to reclaim the space. Legacy archives are also swept by `auto_prune` after `retention_days`.

## Bounded Profile Storage Retention

Each profile under `~/.hermes/profiles/<name>/` keeps its own `cache/` (fetched
pages, spillover, `scratch/` probe homes) and `checkpoints/` trees. Both are
regenerable, and on a long-lived multi-profile install neither is bounded by the
checkpoint auto-prune, which only sees the profile it runs in.

`scripts/profile_retention.py` enforces the bound across every profile. It is a
dry run unless `--apply` is passed, and it writes the full plan to a manifest
(`retention-manifest.dryrun.txt` / `retention-manifest.txt`) **before** deleting
anything:

```bash
python3 scripts/profile_retention.py                  # preview
python3 scripts/profile_retention.py --apply --quiet  # cron form
```

```yaml
retention:
  caches:
    max_age_days: 14          # evict top-level cache entries older than this
    scratch_max_age_days: 3   # cache/scratch probe homes age faster than the rest
    min_age_hours: 6          # never touch anything newer, even over the ceiling
    max_profile_mb: 2048      # per-profile ceiling; oldest eligible entries go first
    clock: content            # scratch ages on its newest file write; "dir" = legacy directory clock
    scratch_cap_mb: 1024      # per-profile cache/scratch cap, independent of the age windows; 0 = off
    content_walk_max_depth: 16          # content-age walk depth cap per entry
    content_walk_max_nodes: 400000      # node cap per sweep, shared by every entry
    content_walk_budget_seconds: 60.0   # wall-clock budget for the whole sweep's walks
  checkpoints:
    keep_last_projects: 5     # always keep the N most recently used workdirs
    max_age_days: 7           # drop projects untouched longer than this (beyond the newest N)
    min_keep_hours: 12        # the ceiling never drops a project touched this recently
    max_profile_mb: 500       # per-profile store cap; oldest remaining projects go first
  gc:                         # home-level sweeps (nothing here belongs to a profile)
    keep_installs: 2          # install stores kept besides the live one
    installs_min_age_hours: 6 # a freshly fetched store is never removed
    throwaway_max_age_days: 3 # ~/tmp-review-*, ~/tmp-clones, generation-pool, work/recovery-fix
    throwaway_min_age_hours: 6
    sweep_installs: true      # false = leave installs/ entirely alone
    sweep_throwaways: true    # false = leave the throwaway trees alone
  sessions:                   # bounded state.db session ceiling (Option C)
    enabled: false            # live pruning needs this AND an explicit --apply (or --force)
    max_store_mb: 1000        # per-store ceiling; 4 stores x 1000 MB = the 4.0 GB fleet cap
    min_age_days: 14          # never delete a session that ended more recently than this
    headroom_mb: 8            # reclaim a little past the overshoot so the next run is quiet
    keep_sources: [discord, telegram, slack, whatsapp, signal]  # never pruned
    root_backup_require: true             # a live prune of the root store needs a proven backup
    root_backup_max_age_hours: 36         # how fresh that backup must be
    root_backup_paths:                    # where the gate looks for a root state.db backup
      - /mnt/mainpc/hermes-backup
      - ~/.hermes/backups
    root_backup_verify_integrity: true    # PRAGMA integrity_check = ok on the backup
    store_overrides:          # per-store backstop override; a missing key inherits the global
      builder:                # store names: default, builder, scout, wiki-keeper, reviewer, acer-worker
        max_store_mb: 1200    # effective-bytes ceiling for this store
        max_sessions: 1150    # total sessions row cap (row count, not just ended)
        max_messages: 160000  # total messages row cap
    store_backup_gate:        # per-store backup gate for every live prune (nightly reaper and gateway tick)
      enabled: true
      profile_backup_paths: [/mnt/mainpc/hermes-backup]  # off-SD Layer-2 snapshots only
      profile_backup_max_age_hours: 96                   # carried_at_epoch age limit
      profile_backup_verify: attested_quick_check        # quick_check=ok in PROFILE-STORES.json
```

The ceiling/row-cap backstops are TTL-respecting by construction: the planner's
age floor is `max(min_age_days, the store's own sessions.retention_days)`, so a
ceiling or row cap can only select sessions the native TTL pass would take. The
walk stops only when effective bytes are within the ceiling **and** sessions and
messages are within their caps, at most 500 victim sessions per store per run; a
cut that would need more fails open (`insufficient_eligible`, nothing deleted).
`store_overrides` lets each store carry its own `max_store_mb`, `max_sessions`
and `max_messages`; a missing key inherits the global value.

Every live prune — the nightly reaper and the gateway's hourly native
auto-maintenance pass — is preceded by the per-store backup gate: the root store
by `root_backup_*` (fresh, integrity-checked backup), each profile store by a
fresh off-SD Layer-2 snapshot copy whose `PROFILE-STORES.json` entry attests
`quick_check == ok` and a matching `dst_bytes`. A dry run records the gate for
every store; a failing gate skips that store (`skipped_backup_gate` in the
nightly receipt, a logged skip with no prune and no throttle stamp on the
gateway tick). The receipt's `readiness` block carries the activation
arithmetic: `phase1_ready` is true only when every store is under its ceiling
and caps, selects zero rows, and passes its backup gate.


The pass only scans `profiles/<name>/cache/` and `profiles/<name>/checkpoints/`,
plus the home-level `gc` roots. It never follows a symlink out of a profile.
A database is protected only while it is **live**: at a canonical path
(`profiles/<name>/state.db*`, `kanban.db*`), sharing a live database's inode, or
held open by a running process. A probe HOME's copy of `state.db` is *not* live
and ages out on its directory mtime like any other cache content — that is what
keeps multi-gigabyte probe/restore directories from becoming immortal.

A scratch entry's own directory mtime only moves when a *direct* child is
created, deleted or renamed, so a probe HOME whose files were last written
months ago still looked fresh after one child was rewritten. `clock: content`
therefore ages `cache/scratch` entries on the **newest** regular-file mtime in
the tree (one archived file never condemns a live tree), while every other cache
entry keeps the directory clock; `CacheEntry.mtime` still means the entry
directory itself, because the pre-delete re-check compares exactly that. An entry
whose walk is truncated by `content_walk_max_depth` / `content_walk_max_nodes` /
`content_walk_budget_seconds` falls back to the directory clock, so a degraded
sweep is exactly as aggressive as before, never more — the manifest then carries
a `# degraded: …` line and the report a `degraded:` line (not an error, exit
code stays 0). `scratch_cap_mb` bounds one profile's `cache/scratch`
independently of the age windows: least-recently-written entries go first until
the surviving sum fits, protected entries count toward the sum but are never
deleted, and the loop stops as soon as the projected survivors fit.
`cache/scratch` entries named after a kanban card — the `t_<id>` token anywhere
in the name, so `t_<id>-…`, `t_<id>_…` and prefixed names like
`hermes-verify-t_<id>-…` all count — are kept while that card is not
`done`/`archived`, so a blocked or queued card keeps its probe files. Re-running
is idempotent: a second pass plans nothing new.

The `gc` sweep keeps the live install store (verified through `/proc` mappings
and symlinks) plus the `keep_installs` newest; `hermes-agent/.worktrees` entries
go only when git does not register them, after `git worktree prune`. Kanban card
workspaces are **not** touched here — `hermes kanban gc --done-retention-days N`
owns those (`archived` immediately, `done` N days after completion, never
`todo`/`in_progress`/`review`).

When the newest checkpoint projects alone exceed `max_profile_mb`, the store
stays above the cap and that is reported: one rollback snapshot per live project
is never sacrificed just to reach the number.

### Bounded session-store ceiling (`state.db`)

The `retention.sessions` policy caps every Hermes session store — the root
`~/.hermes/state.db` and each `~/.hermes/profiles/<name>/state.db` — at
`max_store_mb` (1,000 MB; four stores = a 4.0 GB fleet ceiling). It is
**reactive**: a store under its ceiling loses nothing. Only when a store exceeds
the ceiling does it evict the oldest **ended** sessions until the estimated
reclaim covers the overshoot plus `headroom_mb`. The ceiling is measured on
**live bytes** — the file minus pages already on SQLite's freelist — because a
prune only frees pages and does not shrink the file; measuring the live bytes is
what makes a second run a no-op until real growth refills that space.

Never deleted, by construction: pinned sessions (and the continuations a pin
covers), open/active sessions, archived sessions, and messaging sessions
(`keep_sources`). `kanban.db` and every other database are never opened — a
symlinked `state.db` is refused rather than followed. The
run fails open: if the ended, `min_age_days`-old sessions cannot cover the
overshoot, nothing is deleted and the store is reported as still over ceiling.

The 14-day floor is enforced by the delete itself: the prune verb receives both
the activity cutoff and an `ended_before` bound, so a session that ended inside
the window is never removed whatever its last activity. The victim manifest is
written before the first mutation and is the deleted set; a row the delete verb
refuses (a live write guard) is reported as `refused` in the receipt rather
than silently dropped.

```bash
python3 scripts/session_store_retention.py                    # dry run (default)
python3 scripts/session_store_retention.py --apply            # live, needs enabled: true
python3 scripts/session_store_retention.py --apply --force    # deliberate manual live run
python3 scripts/session_store_retention.py --json             # machine-readable receipt
```

Every run writes a victim manifest **before** the first mutation
(`<home>/state/retention/session-retention-<stamp>.manifest.txt`) and a JSON
receipt (`...json`) carrying per store: path, size before/after, ceiling,
overshoot, rows considered/eligible/selected/deleted, skipped counts by reason
(`active`, `no_activity`, `too_young`, `pinned`, `archived`, `messaging`), estimated and
measured reclaimed bytes, backup-gate status, the candidate list, and the
`dry_run` flag. `--dry-run` performs no database content write: the store's
bytes and mtime are unchanged. (Reading a WAL-mode copy through the persistence
layer can leave the empty `<store>-shm`/`<store>-wal` sidecars SQLite
materializes for a read; live stores already carry both.)

**Kill switch:** `HERMES_RETENTION_SESSIONS_DISABLED=1` in the environment skips
every store before any database is opened. `retention.sessions.enabled: false`
(the default) additionally refuses `--apply`; the scheduled entry is expected to
run dry until the first activation cycle is reviewed.

### Scheduled run and activation

The pruner rides the existing daily `hermes-disk-reaper` maintenance job
(04:40 local, `~/.hermes/scripts/hermes-disk-reaper.py`) as one step alongside
the profile-cache and Docker-image retention steps — no separate cron job, so
its cadence is that job's schedule (`hermes cron edit hermes-disk-reaper` to
change it). The step's mode is explicit on the reaper:
`--session-retention-mode auto|dry-run|apply|off` (default `auto`).

One cycle, by hand (safe, deletes nothing unless the config flag is on):

```bash
# what the scheduled step runs; --if-enabled = the config flag decides live vs dry
python3 ~/.hermes/hermes-agent/scripts/session_store_retention.py \
    --hermes-home ~/.hermes --apply --if-enabled --summary

# report only, regardless of config
python3 ~/.hermes/hermes-agent/scripts/session_store_retention.py \
    --hermes-home ~/.hermes --dry-run --summary
```

**First activation is dry-run only.** With `retention.sessions.enabled: false`
(the shipped default) the scheduled step is a dry run: it lists the candidate
set, writes the receipt and manifest, deletes nothing, and exits 0. Review that
receipt, then flip the durable switch in the **root** `~/.hermes/config.yaml`:

```yaml
retention:
  sessions:
    enabled: true        # live from the next scheduled cycle
```

The next 04:40 run applies the plan through the prune verb; the root store is
still gated on a fresh integrity-checked backup (below), and the kill switch
still wins over everything. To roll back: set `enabled: false` (or export
`HERMES_RETENTION_SESSIONS_DISABLED=1` in the cron/gateway environment), then
restore the gated backup with the runbook described next.

Every run leaves a greppable trail: the JSON receipt and victim manifest under
`~/.hermes/state/retention/`, one `session-retention mode=… stores=… deleted=…
skipped=… receipt=…` line in `~/.hermes/logs/` (structured logger) and the same
line on the reaper's cron stdout.

**Backup gate and rollback.** A live run against the root store first requires a
fresh backup from `root_backup_paths` (younger than `root_backup_max_age_hours`,
`PRAGMA integrity_check` = `ok` when `root_backup_verify_integrity` is set). No such
backup means the root store is skipped with a recorded reason and the profile
stores still run. To roll back, restore that gated `state.db` with the restore
runbook (`attachments/t_63c50d14/restore-runbook-2026-12-06-snapshot.md`, steps
0–8): stop `hermes-gateway` and `hermes-dashboard`, move `state.db`/`-wal`/`-shm`
aside (never delete), copy the backup into place, `chown`/`chmod 600`,
`PRAGMA integrity_check` = `ok`, restart.

A prune only moves pages to the freelist — the file does **not** shrink. Disk is
returned by the sanctioned offline pre-start VACUUM
(`touch ~/.hermes/state/vacuum-on-next-boot`, run by
`hermes-state-vacuum-pre.service`), never by this tool. The reclaim figure is an
estimate from the store's dbstat ratio; a run can end marginally above the
ceiling and the next run takes the remainder, never more than one session
beyond the target.

## Best Practices

- **Enable checkpoints only when you need them** — `hermes chat --checkpoints` or per-agent `enabled: true`.
- **Use `/rollback diff` before restoring** — preview what will change to pick the right checkpoint.
- **Use `/rollback` instead of `git reset`** when you want to undo agent-driven changes only.
- **Check `hermes checkpoints status` occasionally** if you use checkpoints regularly — shows which projects are active and what the store costs you.
- **Combine with Git worktrees** for maximum safety — keep each Hermes session in its own worktree/branch, with checkpoints as an extra layer.

For running multiple agents in parallel on the same repo, see the guide on [Git worktrees](./git-worktrees.md).
