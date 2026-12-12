`END-OF-BUNDLE-MARKER-7Q4` confirmed visible in full.

---

## 1. Status of First-Review Summary Table

| # | First-review item | Status | Deciding code location & remaining scenario (if any) |
|---|---|---|---|
| 1 | Orphan detection misses living child when queue has no `RUNNING` entry | **CLOSED** | `standalone/keeper.py`: `decide()` calls `qlive.alive_reasons(str(rt))` (fail-closed on non-empty or exception), checks `heartbeat.json` (`state == "RUNNING"` or unreadable), and checks queue `status == "RUNNING"`. *(New operational liveness trap from the `heartbeat.json` rule is tracked in §2.)* |
| 2 | `start_worker.sh` non-zero rc ignored and clears `KEEPER_ATTENTION` | **CLOSED** | `standalone/keeper.py`: `act()` returns `"attention"` on `(OSError, SubprocessError)` and on `r.returncode != 0`; `main()` unlinks `KEEPER_ATTENTION` only on `decision == "healthy"` (and not in `--dry-run`). |
| 3 | `lock_free()` takes `LOCK_EX` in reverse order of `acquire_singleton()` | **CLOSED** | `standalone/keeper.py`: replaced with read-only `lock_held()` over `/proc/locks`; never calls `flock()`. Validated on Linux host FS (`103:02`). *(Filesystem/namespace caveats and `->` line matching are tracked in §2.)* |
| 4 | Start budget defeated (`BLOCKED`, `done` drop, corrupt state fail-open, clock skew, no backoff, hourly alert clear) | **PARTLY** | 5 of 6 fixed (`BLOCKED` excluded from `RAN`, `load_state()` fails closed, no time window removes clock-skew/hourly-clear defeat). **Still open — removal / `qretry` reset**: in `progress()` + `decide()`, `fp` hashes the *current* set of completed `(id, run_id)` pairs (`same = [x for x in state["starts"] if x[1] == fp]`). Concrete scenario: queue has `[ran("a"), E("b")]`, 3 starts fail (`attention` at `fp1`); operator removes `"a"` or runs `qretry a` (`"a"` becomes `PENDING`) -> `fp` changes to `fp2 = hash([])` -> `len(same) == 0` -> budget resets to 0 with no completed run, contradicting rule #9 and `progress()`'s docstring. |
| 5 | Blocking `QueueLock` can permanently wedge `keeper.lock` silently | **CLOSED** | `standalone/keeper.py`: `read_queue()` polls `LOCK_EX \| LOCK_NB` up to `QUEUE_LOCK_WAIT_S` (10 s) -> `"attention"`; `main()` catches `BlockingIOError` on `keeper.lock` separately from other `OSError`s. |
| 6 | Stuck tmux session causes silent permanent `"wait"` | **PARTLY** | `keeper.py` `decide()` now persists `wait_since` and escalates to `"attention"` at `WAIT_LIMIT_S` (1200 s). **Still open in `standalone/start_worker.sh`**: does not set `remain-on-exit off` on the created session. Scenario: if `~/.tmux.conf` has `set -g remain-on-exit on`, normal expiry leaves a dead session -> keeper never restarts and escalates to `attention` after 20 min; also a worker crashing within 2 s still makes `start_worker.sh` return 0. *(Additionally, `wait_since` persistence in `act()` is currently untested; see §5.)* |
| 7 | Uncaught exceptions & second fail-open path in `main()`/`decide()` | **CLOSED** | `standalone/keeper.py`: single `read_queue()` in `decide()`, top-level `try/except Exception` in `main()`, `try/except OSError` around recording/alerting, `att.unlink(missing_ok=True)`. |
| 8 | `rt.parent.parent / "KEEPER_STOP"` brittle + stop-file TOCTOU race | **PARTLY** | `stop_file()` resolves `rt`, supports `--machine-stop`, checks `exists() or is_symlink()`, and `act()` re-checks before `subprocess.run()`. **Still open**: (a) new bug — `main()` calls `os.chdir(HERE.parent)` *before* `stop_file()`/`decide()` resolve relative `--runtime` or `--machine-stop`, so a relative path misses the stop file when invoked outside `HERE.parent` (§2); (b) `start_worker.sh` still does not check `KEEPER_STOP` (small TOCTOU window). |
| 9 | `admissible()` diverges on relative `requires[].queue` under cron `cwd=$HOME` | **CLOSED** | `main()` calls `os.chdir(HERE.parent)` and cron line does `cd "$UPB_REPO"`. *(Fix relative CLI path resolution before `chdir`, §2.)* |
| 10 | Path/config drift between `keeper.py` CLI args and `start_worker.sh` (`env.sh`) | **PARTLY** | Closed for the cron line (both derive from `env.sh`'s `$UPB_RUNTIME`). Still open for manual CLI invocations with custom `--queue`/`--runtime` and default `--start-cmd`: `start_worker.sh` ignores `--queue`/`--runtime` and always uses `$UPB_RUNTIME/queues/$NAME.json` and `$UPB_RUNTIME/worker/$NAME`. |
| 11 | `disk_usage(rt)` only checks runtime mount; `--dry-run` creates lock files | **CLOSED** | `decide()` checks `min` across `rt` and `Path(args.queue).resolve().parent`; `lock_held()` uses `os.stat` only and creates nothing. *(Minor: `--dry-run` still creates 0-byte `keeper.lock` and `<queue>.lock` via `"a+"`, which is acceptable for safe locking.)* |
| 12 | `tests/test_keeper.py` misses critical mutations & scenarios | **PARTLY** | Major improvement (26 tests, 3 real Linux tests, corrupt state flipped to fail-closed), but critical new code paths (`wait_since` persistence in `act()`, pre-start `stop_file` re-check, queue-mount disk check) and the pipe-blocking regression test are untested or dead (§5). |
| 13 | `docs/STANDALONE.md` ("Keeper" disable/uninstall docs) not in bundle | **OPEN** | Still absent from the review bundle; disable/uninstall documentation remains unverified. |

*(First-review self-check: none of the 13 first-review findings was mistaken. One recommendation in Row 3 — adding a retry in `acquire_singleton()` — became unnecessary once the keeper stopped taking `flock()`.)*

---

## 2. New Defects & Deep Review of Rewrite

### A. `os.chdir(HERE.parent)` before resolving CLI paths (**NEW DEFECT — medium**)
In `main()`:
```python
rt = Path(args.runtime).resolve()
if not rt.is_dir() or not os.path.isfile(args.queue): ...
...
os.chdir(HERE.parent)
decision, detail = act(args, rt, now)
```
`args.runtime`, `args.queue`, `args.machine_stop`, and `args.proc_locks` are left unresolved on `args`. Inside `decide()` and `stop_file()`, `Path(args.runtime).resolve()` and `Path(args.machine_stop)` execute **after** `os.chdir(HERE.parent)`.
- **Concrete scenario**: Operator runs `python3 /repo/standalone/keeper.py --queue /abs/q.json --runtime ./rt --name standalone --machine-stop ./STOP` from `/srv/upb`. `main()` verifies `./rt` exists and locks `/srv/upb/rt/keeper.lock`, then `chdir`s to `/repo`. `stop_file()` checks `/repo/STOP` and `/repo/rt/KEEPER_STOP` (missing both!), `lock_held()` checks `/repo/rt/worker.lock` (`ENOENT` -> `False`), `alive()` and `heartbeat.json` check `/repo/rt` (empty!), `load_state()` checks `/repo/rt/keeper_state.json` (`ENOENT` -> empty budget!). All safety guards keyed off `--runtime` or `--machine-stop` silently fail open.
- Does not affect the cron line (which uses absolute `$UPB_RUNTIME` paths and `cd "$UPB_REPO"`), but is a real bug for any CLI invocation with relative paths.
- **Fix**: Before `os.chdir(HERE.parent)`, set `args.runtime = str(rt)`, `args.queue = str(Path(args.queue).resolve())`, `args.proc_locks = os.path.abspath(args.proc_locks)`, and if `args.machine_stop`: `args.machine_stop = os.path.abspath(args.machine_stop)` (use `abspath`, not `resolve()`, so a broken symlink still passes `is_symlink()`).

### B. `lock_held()` and `/proc/locks` parsing
- **Major/minor > 255**: **OK.** Linux `fs/locks.c` prints `%02x:%02x:%lu`, which does not truncate values `>= 0x100`; Python `f"{major:02x}:{minor:02x}:{ino}"` matches (`259:2` -> `103:02`).
- **Bind mounts**: **OK** on ext4/xfs (same `super_block`, so `stat().st_dev == inode->i_sb->s_dev`).
- **Btrfs subvolumes / OverlayFS / NFS**: **RISK (medium if runtime/queue ever moves off ext4/xfs).** On Btrfs subvolumes, `stat(2)` returns the subvolume's anonymous `st_dev` while `/proc/locks` prints `inode->i_sb->s_dev` (mismatch -> silent `False`). On OverlayFS, `stat(2)` returns overlay `st_dev` while `flock` locks the underlying upper/lower inode (mismatch -> silent `False`). On NFS, `flock` may be emulated as `POSIX` in `/proc/locks` (mismatch against `"FLOCK"` -> silent `False`). Confirm the second DGX worker's filesystem by running the `@linux` tests on both machines, and document the ext4/xfs host-FS requirement.
- **PID namespaces**: **RISK (low on bare-metal cron+tmux).** Linux `locks_show()` hides locks whose holder PID is not visible in the reader's PID namespace -> silent `False` if keeper and worker ever run in different containers/PID namespaces.
- **`->` WAITING line & loose substring match**: **MINOR DEFECT (low).** `if "FLOCK" in f and want in f:` matches blocked waiter lines (`1: -> FLOCK ADVISORY WRITE ...`) as well as holder lines. Checking `len(f) >= 6 and f[1] == "FLOCK" and f[5] == want` restricts to actual holders in the exact columns.
- **POSIX locks**: **OK.** `queue_worker.py` uses `fcntl.flock` (`FLOCK` in `/proc/locks`), so rejecting `POSIX` is correct on local FS.
- **Inode reuse / unlinking**: **ACCEPTABLE.** Neither `queue_worker.py` nor `keeper.py` unlinks `worker.lock` / `<queue>.worker.lock`; external deletion of a live lock file already breaks `flock` singleton semantics in `queue_worker.py` itself. Two existing non-hardlinked files on the same superblock cannot share an inode.

### C. Heartbeat rule & `queue_worker.py`'s `beat()` calls (**NEW DEFECT — high operational liveness trap**)
Reading `standalone/queue_worker.py` (`beat()`, `run_command()`, `main()`):
- **Normal expiry**: `queue_worker.py` checks `time.monotonic() - started < args.max_runtime_s` only between loop iterations, right after `beat()` (which writes `{"state": "IDLE", "entry": None, "child_pid": None, ...}`) and `time.sleep(1)` (or `poll_s`). Therefore, on a **normal** expiry:
  - `heartbeat.json` has `state: "IDLE"` and `child_pid: null` — **UNLESS** `beat()` silently failed (`except Exception: pass` inside `beat()`, e.g. transient I/O/space error) or the worker crashed in the narrow window between `save_queue()` and the post-entry `beat()`.
- **Post-recovery dead-end (concrete scenario)**:
  1. Worker is running `e1`; `heartbeat.json` has `{"state": "RUNNING", "entry": "e1", "child_pid": 4242}`.
  2. Worker dies (OOM/SIGKILL/reboot); `e1` also dies (or is killed).
  3. Keeper reports `attention` and instructs `"resolve with qrecover.py / qstale.py"`.
  4. Operator runs `qrecover.py` / `qstale.py` -> `e1` is marked `FAILED`/`PENDING` in the queue; no process is alive.
  5. **`qrecover.py` does not touch `heartbeat.json`**, so `heartbeat.json` still has `state: "RUNNING"` (and `child_pid: 4242`).
  6. Every subsequent keeper tick hits `hb.get("state") == "RUNNING"` and latches `KEEPER_ATTENTION` forever with `"the last heartbeat says a job was RUNNING (e1) when the worker went away: resolve it first"` — never telling the operator that `heartbeat.json` itself must be removed/cleared (or a worker started manually once).
- **PID reuse on `child_pid`**:
  - After normal expiry of `standalone/queue_worker.py`, `child_pid` is `None`, so no PID-reuse risk.
  - After crash/kill (before `heartbeat.json` is cleared) — or if a safeguards-v3 worker ever wrote `last_job.json` in the same runtime dir (`qlive._job_records()` reads `last_job.json`, which never clears `child_pid`) — PID reuse of `child_pid` as an unrelated session/pgrp leader latches `attention` forever until `heartbeat.json` / `last_job.json` is removed.
- **Minimal fix**: In the `heartbeat.json` attention message, explicitly state how to clear it after confirming the job is dead and the queue entry is resolved (e.g., remove `heartbeat.json` or start the worker manually once), and document this alongside `qrecover.py` (or have `keeper.py` ignore `hb["state"] == "RUNNING"` only when `hb["entry"]` is in a terminal state in the queue *and* `qlive.alive_reasons()` is empty — though keeping the explicit manual clear + clear error message is safer against manual queue edits).

### D. Start budget with no time window & reset procedure
- **Is no time window the right trade?** **YES for safety.** A sliding window (like 3/hour) restarts broken jobs 72x/day and flaps alerts. Latching `attention` after 3 starts without a completed run is the right failure mode for a 10-minute GPU cron.
- **Legitimate scenarios that can reach 3 starts without a completed run**:
  1. Transient 30-minute outage in `start_worker.sh` / `env.sh` / `tmux` (3 ticks -> latches permanently even after the outage clears).
  2. Three separate worker lifetimes where every attempted entry fails `source_identity` or `preflight` (`status: "BLOCKED"`, not in `RAN`) and no other entry runs in between.
  3. Three worker starts cleanly stopped/restarted by an operator before finishing any entry, or 3 `stop_file` race hits in `act()` (which count against the budget without starting).
  In all these cases, latching `attention` and requiring human inspection is reasonable **except** for the `stop_file` race burning budget (easy fix below).
- **Bug in `progress()` (contrary to docstring)**: Removing a finished entry or running `qretry` on a finished entry changes `fp` and resets the budget to 0 (§1 Row 4). Fix: persist seen completed `(id, run_id)` pairs (or only reset a consecutive-start counter when `current_ran - seen_ran` is non-empty).
- **Is `rm keeper_state.json` safe as a reset procedure?** Mostly **yes**: `load_state()` treats missing `keeper_state.json` as `{"starts": []}`, `KEEPER_ATTENTION` stays until `"healthy"`, and worst case if the underlying defect wasn't fixed is 3 more attempts (30 min). Minor caveats: (a) `rm` doesn't hold `keeper.lock` (benign race: worst case an in-flight keeper recreates it), (b) it also clears `wait_since` (acceptable because if a stuck session exists, `session_exists` runs before budget anyway).

### E. Bookkeeping of `wait_since` and `_dirty`
- Logic in `decide()` and `act()` is mostly sound (`_dirty` is popped before `atomic_write`, never written to disk; `wait_since` is cleared on `"healthy"` and when session disappears; `--dry-run` does not persist it).
- **Minor issues**:
  1. `load_state()` checks `isinstance(s.get("wait_since", 0), (int, float))`, which accepts `bool` (`True`) and `float("nan")` (Python's `json.loads` accepts literal `NaN`). With `wait_since = NaN`, `abs(now - since) >= WAIT_LIMIT_S` is permanently `False` -> permanent silent `"wait"`. Fix: require `isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w)`.
  2. If `wait_since` was set, then `KEEPER_STOP` is placed for >20 min of maintenance, then `KEEPER_STOP` is removed while a newly started worker is in its 2 s pre-lock window, `wait_since` from before maintenance triggers one spurious `"attention"` tick (self-clears on the next `"healthy"` tick).
  3. On `decision == "start"`, `dirty` is not persisted if `shlex.split(args.start_cmd)` raises `ValueError` before `atomic_write` (benign: cleared next round).
  4. `state["starts"]` stores an unused 3rd element `len(state["starts"])` (saturates at 50; harmless legacy artifact).

### F. Order: "record the start, re-check the stop file, run the command"
- **Recording before `subprocess.run()`**: **GOOD** — a hanging/killed/failing start command still consumes budget.
- **Re-checking `stop_file(args)` AFTER `atomic_write`**: **MINOR DEFECT.** Because `decide()` can spend up to ~45 s (10 s `QueueLock` + 20 s `tmux` + 15 s `systemctl`), an operator touching `KEEPER_STOP` during `decide()` currently burns 1 of the 3 start-budget slots unnecessarily. Move the `stop_file(args)` check to *before* `atomic_write` (and optionally also check `KEEPER_STOP` inside `start_worker.sh`).
- **`keeper_start.out` file vs pipe**: **GOOD** — writing to a regular file prevents a grandchild inheriting stdout/stderr from blocking `subprocess.run()`.
- **`keeper.lock` fd inheritance**: **SAFE** — Python 3 opens files `O_CLOEXEC` (PEP 446) and `subprocess.run()` defaults to `close_fds=True`, so `keeper.lock` is not leaked to the worker.

---

## 3. Liveness: Every State With Pending Admissible Work, Nothing Alive, and No Start

| # | State | Decision / exit | `KEEPER_ATTENTION`? | `keeper_decisions.jsonl`? |
|---|---|---|---|---|
| 1 | Cron/`env.sh` fails (`config/local.env` missing/incomplete, wrong `SHELL`, bad `PATH`/`$UPB_PY`) | `keeper.py` never runs | **NO** | **NO** *(and not in `keeper_cron.log` with current cron line!)* |
| 2 | `--runtime` dir or `--queue` file missing | stderr + exit 2 | **NO** | **NO** |
| 3 | Another process holds `<runtime>/keeper.lock` | silent exit 0 | **NO** | **NO** |
| 4 | Stop file exists (`<runtime>/KEEPER_STOP` or machine stop, incl. broken symlink) — in `decide()` or `act()` | `"stopped"` | **NO** (intentional) | **YES** |
| 5 | `/proc/locks` unreadable or `os.stat` non-`ENOENT` error on worker locks | `"attention"` | **YES** | **YES** |
| 6 | False-positive `lock_held()` (unrelated `FLOCK` on same inode, e.g. `LOCK_SH`, hard link, or `->` waiter) | `"healthy"` *(silent!)* | **NO** *(clears it!)* | **NO** |
| 7 | `keeper_state.json` unreadable or malformed | `"attention"` | **YES** | **YES** |
| 8 | `tmux` missing / times out / errors (`session_exists` -> `None`) | `"attention"` | **YES** | **YES** |
| 9 | Stuck/empty tmux session `upb-<name>` without lock (e.g. `remain-on-exit on`) | `"wait"` (<20 min) -> `"attention"` (>=20 min) | **NO** (<20 m), **YES** (>=20 m) *(NO forever if `wait_since` is `NaN`)* | **YES** |
| 10 | `qlive.alive_reasons()` raises, or false-positive (PID reuse on stale `heartbeat.json`/`last_job.json`, stale systemd scope, `job.lock`) | `"attention"` | **YES** | **YES** |
| 11 | `heartbeat.json` unreadable/malformed, **or `state == "RUNNING"` left behind after `qrecover.py`/`qstale.py` (or failed `beat()`)** | `"attention"` | **YES** | **YES** |
| 12 | `<queue>.lock` held >10 s, or queue JSON unreadable/malformed/duplicate IDs | `"attention"` | **YES** | **YES** |
| 13 | Queue still has an entry with `status == "RUNNING"` (orphan) | `"attention"` | **YES** | **YES** |
| 14 | `admissible(entries)` raises an exception | `"attention"` | **YES** | **YES** |
| 15 | External `requires[].queue` file temporarily unreadable (`requirement_check` -> `"WAIT"`) | `"idle"` | **NO** | **NO** |
| 16 | Free disk unreadable or `< min_free_gb` (on runtime or queue FS) or `min_free_gb` is `NaN` | `"attention"` | **YES** | **YES** |
| 17 | Start budget exhausted (3 starts at current `fp`, incl. transient failures, `BLOCKED` preflights, or `stop_file` race) | `"attention"` | **YES** | **YES** |
| 18 | `--dry-run` enabled | `"start(dry-run)"` | **NO** | **YES** |
| 19 | `start_cmd` fails (`shlex` error, `OSError`, timeout 120 s, non-zero rc) | `"attention"` | **YES** | **YES** |
| 20 | Any other exception in `main()`/`act()` (bad `--min-free-gb`, `atomic_write` `OSError`, non-`BlockingIOError` on `keeper.lock`) | `"attention"` | **YES** (best-effort) | **YES** (best-effort) |
| 21 | Relative `--queue` passed from `cwd != HERE.parent` (`os.chdir` bug) | `"attention"` | **YES** | **YES** |
| 22 | `start_worker.sh` returns 0 without starting the right worker (path drift on manual CLI, or `remain-on-exit on` hiding a <2 s crash) | `"start"` (until 3 starts -> `"attention"`) | **NO** (until tick 4 -> **YES**) | **YES** |

---

## 4. Safety: Every Path from `main()` to `subprocess.run(start)`

There is **only one** start call site in `standalone/keeper.py`: `subprocess.run(cmd, ...)` inside `act()`. The **unique** path from `main()` to it is:

1. `main()` validates `rt.is_dir()` and `isfile(args.queue)` (else exit 2).
2. **Cond 1 (keeper singleton)**: `main()` opens `rt / "keeper.lock"` and takes `LOCK_EX | LOCK_NB` (`BlockingIOError` -> return 0; other error -> `attention`).
3. `main()` parses `float(args.min_free_gb)`, calls `os.chdir(HERE.parent)`, and calls `act(args, rt, now)`.
4. `act()` calls `decide(args, now)` and proceeds only if `decision == "start" and not args.dry_run`.
5. `decide()` has **only one** `return "start", ...` (its last line). Reaching it requires passing every check sequentially in the same round:
   - **Cond 2a (stop files)**: `stop_file(args)` is `None`.
   - **Cond 3 (worker locks)**: both `held(<queue>.worker.lock)` and `held(<rt>/worker.lock)` are `False` (neither `None` nor `True`).
   - **State**: `load_state(rt)` returns `err is None`.
   - **Cond 4 (tmux)**: `session(args.name)` is `False` (neither `None` nor `True`).
   - **Cond 5 (living job & heartbeat)**: `alive(str(rt))` returns `[]` without raising; `heartbeat.json` is missing or a dict with `state != "RUNNING"`.
   - **Cond 6 (queue & orphans)**: `read_queue(args.queue)` succeeds under bounded `<queue>.lock`; zero entries have `status == "RUNNING"`.
   - **Cond 7 (admissible)**: `admissible(entries)` returns non-`None` without raising (on a deep copy, from `HERE.parent`).
   - **Cond 8 (disk)**: `min(disk_usage(rt), disk_usage(queue.parent)) / 2**30 >= args.min_free_gb`.
   - **Cond 9 (budget)**: `len([x for x in state["starts"] if x[1] == fp]) < MAX_STARTS`.
6. Back in `act()`: parses `cmd`, persists updated `state` via `atomic_write`, passes **Cond 2b (stop-file re-check)** `stop_file(args) is None`, opens `keeper_start.out`, and calls `subprocess.run(cmd, ...)`.

**Can any exception path reach `subprocess.run(cmd, ...)`?**
**No.** The only caught exceptions that allow execution to continue toward `"start"` are `FileNotFoundError` on `os.stat(lock_path)` (nonexistent lock file cannot be held), `FileNotFoundError` on `heartbeat.json` (fresh runtime), and `FileNotFoundError` on `keeper_state.json` (fresh/reset state). Every other exception in `decide()`, `act()`, or `main()` either returns `"attention"` / `0` or unwinds to `main()`'s `except Exception`, bypassing `subprocess.run()`.

**Residual safety caveats** (code passes all 9 checks, yet a condition can be undermined):
1. Relative `--runtime` or `--machine-stop` with `cwd != HERE.parent` (`os.chdir` bug, §2A).
2. Non-standard FS (Btrfs subvolume / OverlayFS / NFS) or cross-PID-namespace `/proc/locks` false negative (§2B).
3. Condition 9 reset by removing or `qretry`-ing a completed entry (§1 Row 4).
4. Sub-second TOCTOU between `act()`'s stop-file re-check and `start_worker.sh` (`start_worker.sh` does not re-check `KEEPER_STOP`).

---

## 5. Tests: Mutations Killed, Surviving Mutations, and Tests That Cannot Fail

### First-review mutations now **KILLED**
1. Recording `keeper_state.json` *after* running `start_cmd` (`test_a_start_is_recorded_before_it_runs_counted_and_stops_at_three`).
2. Including `BLOCKED` / `HELD` / `PENDING` in `RAN` (`test_the_start_budget_counts_completed_runs_only_and_has_no_window`).
3. Skipping `QW.apply_reconciliation(q, None)` (`test_a_dependency_block_that_recovered_is_admissible_as_the_worker_sees_it`).
4. Mutating `entries` in-place in `admissible()` (removing `copy.deepcopy`) (same test).
5. Dropping `=` prefix in `=upb-{name}` (`test_a_start_is_recorded_before_it_runs_counted_and_stops_at_three`).
6. Ignoring non-zero `start_cmd` exit code (`test_a_start_command_that_fails_is_attention_is_counted_and_does_not_clear_the_flag`).
7. Clearing `KEEPER_ATTENTION` on `"start"` or `"dry-run"` (`test_attention_is_cleared_only_by_a_healthy_round`).
8. Failing open on corrupt `keeper_state.json` (`test_a_state_file_that_cannot_be_trusted_is_not_an_empty_history`).
9. Skipping `qlive.alive_reasons()` (`test_orphans_block_the_start_however_they_show`, `test_the_real_liveness_check_sees_a_living_child_recorded_by_the_worker`).
10. Blocking indefinitely on `<queue>.lock` (`test_a_queue_lock_that_is_never_released_is_a_bounded_wait_not_a_hang`).
11. Never escalating `"wait"` to `"attention"` in `decide()` (`test_a_session_without_the_lock_waits_then_asks_for_attention_and_never_starts`).
12. Removing `os.chdir(HERE.parent)` (`test_the_keeper_decides_from_the_repository_directory_whatever_cron_gives_it`).
13. Ignoring broken symlink / symlinked `--runtime` in `stop_file()` (`test_manual_stop_files_are_respected_wherever_they_are`).
14. Uncaught exceptions crashing instead of recording `"attention"` (`test_errors_are_a_recorded_attention_never_a_crash_or_a_start`).

### Mutations that **SURVIVE** (including new ones)
1. **Deleting `if dirty and not args.dry_run and decision != "start": QW.atomic_write(...)` in `act()`** — survives all 26 tests! In production, a stuck tmux session would then wait forever and never escalate to `attention`.
2. **Deleting the pre-start `stop_file(args)` re-check in `act()`** — survives all 26 tests!
3. **Reverting `stdout=o` to `capture_output=True` (the pipe-blocking bug!)** — survives all 26 tests (see dead test #1 below)!
4. **Checking `disk_usage` only on `rt` (dropping `Path(args.queue).resolve().parent`)** — survives all 26 tests (`rt` and `qf` share `tmp_path`).
5. **Removing `missing_ok=True` from `att.unlink(missing_ok=True)`** — survives all 26 tests (`real()` ignores `stderr`).
6. **Dropping `abs(...)` on `now - since` in `decide()`** (backward clock jump on `wait_since`) — survives.
7. **Removing `timeout=120` on `subprocess.run(cmd)`** — survives (no timeout test).
8. **Breaking the default `start_worker.sh` command construction** (`args.start_cmd is None`) — survives (every CLI test passes `--start-cmd`).
9. **Matching `->` waiter lines in `lock_held()`** — survives (no `->` line in test table).
10. **Dropping `not isinstance(x[0], bool)` in `load_state()`** — survives.
11. **Removing `if not isinstance(hb, dict): raise ValueError(...)`** — survives CLI runs (would raise `AttributeError` in `decide()` directly, untested with JSON `[]`).

### Tests that **CANNOT FAIL** (or fail to test their stated property)
1. **`test_linux_normal_expiry_then_restart_runs_each_entry_once` (line with `bash -c 'sleep 20 &'`)**:
   ```python
   assert wait_for(lambda: status(a)["e2"] not in ("PENDING", "RUNNING"))
   t = time.monotonic(); assert real(a, "bash -c 'sleep 20 &'").startswith(("healthy:", "idle:", "start:")) and time.monotonic() - t < 10
   ```
   At this point the 30 s worker is still alive (and both entries are already finished), so `decide()` returns `"healthy"` or `"idle"` and **never invokes `"bash -c 'sleep 20 &'"`**. This test passes even if the pipe-blocking bug is reintroduced.
2. **`test_stop_files_stop_the_command_too` (last 3 lines)**:
   Comment claims `# a stop that appears while the round is deciding`, but the test unlinks `stop` and runs `start="true"` — never creating a stop file during `decide()`.
3. **`test_the_start_budget_counts_completed_runs_only_and_has_no_window` (removal check)**:
   After writing `[E("b")]`, the test manually overwrites `keeper_state.json` with 3 starts at the *new* fingerprint `progress([E("b")])`, masking the real bug that removing `ran("a")` resets the budget.
4. **`test_the_lock_table_is_read_never_taken` (final `with open(f, "a+")` block)**:
   Because `table` already contains `key`, asserting `lock_held(f, table) is True` while holding `flock(f)` would still pass even if `lock_held()` actually called `flock(LOCK_EX | LOCK_NB)`! To prove `lock_held()` reads the table without taking the lock, assert `lock_held(f, empty_table) is False` while a child process holds `LOCK_EX` on `f` (or hold `flock` in a child and verify `lock_held` succeeds without contending).

---

## 6. Cron Line, `env.sh`, Disable, and Uninstall Procedure

### Cron line: **CORRECT** (do not install as written)
Problems with:
```cron
*/10 * * * * . REPO/standalone/env.sh && cd "$UPB_REPO" && "$UPB_PY" standalone/keeper.py --queue "$UPB_RUNTIME/queues/standalone.json" --runtime "$UPB_RUNTIME/worker/standalone" --name standalone --machine-stop "$UPB_RUNTIME/KEEPER_STOP" >> "$UPB_RUNTIME/worker/standalone/keeper_cron.log" 2>&1 # upb-keeper-standalone
```
1. **Error blindness on `. env.sh` / `cd`**: In bash, `A && B && C >> log 2>&1` redirects ONLY `C`. If `. REPO/standalone/env.sh` returns `2` (missing `config/local.env` or variable) or `cd` fails, its stderr is NOT written to `keeper_cron.log` (silently lost if no local MTA). *(Do NOT naively wrap `{ . env.sh && ...; } >> "$UPB_RUNTIME/..."` — bash expands the outer redirection before running `. env.sh`, when `$UPB_RUNTIME` is empty!)*
2. **Minimal cron `PATH` (and locale)**: Cron defaults to `PATH=/usr/bin:/bin`. If `tmux` or `git` (used by `upb_commit` in `start_worker.sh`) or `nvidia-smi` lives in `/usr/local/bin`, or if cron spawns a brand-new `tmux` server daemon inheriting cron's minimal `PATH`/`LANG`, `session_exists()` or `start_worker.sh` fails.
3. **Dependence on `SHELL=/bin/bash`**: `env.sh` uses bash-only syntax (`BASH_SOURCE`, `[[`, `${!v:-}`, `((`). Setting `SHELL=/bin/bash` at top of crontab is mandatory (and worth keeping explicit).
4. **Undated stdout in `keeper_cron.log`**: `keeper.py` prints `healthy: ...` with no UTC timestamp, making it hard to tell from `keeper_cron.log` when cron last ticked.

**Corrected crontab entries** (with literal `REPO` and `RUNTIME` paths, or explicit fallback log for `env.sh` failure; for one-night dry run add `--dry-run` right after `standalone`):
```cron
SHELL=/bin/bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
*/10 * * * * { . /ABS/REPO/standalone/env.sh && cd "$UPB_REPO" && "$UPB_PY" standalone/keeper.py --queue "$UPB_RUNTIME/queues/standalone.json" --runtime "$UPB_RUNTIME/worker/standalone" --name standalone --machine-stop "$UPB_RUNTIME/KEEPER_STOP"; } >> /ABS/RUNTIME/worker/standalone/keeper_cron.log 2>&1 # upb-keeper-standalone
```
*(Using the literal `/ABS/RUNTIME/worker/standalone/keeper_cron.log` on the outer `{ ...; }` captures `env.sh` `return 2` and `cd` errors too while keeping `$UPB_RUNTIME` as the single source of truth for the CLI args. Also add an ISO UTC timestamp to `keeper.py`'s stdout line.)*

### Disable & Uninstall procedure
- **Disable (ACCEPT, with clarification)**:
  - Per-queue: `touch "$UPB_RUNTIME/worker/standalone/KEEPER_STOP"` (re-enable: `rm` it).
  - Machine-wide: `touch "$UPB_RUNTIME/KEEPER_STOP"`.
  - Clarify in `docs/STANDALONE.md` that `KEEPER_STOP` stops future starts only; it does not stop an already-running worker.
- **Uninstall (NOT PROVIDED in bundle — required safe procedure)**:
  1. `touch "$UPB_RUNTIME/worker/standalone/KEEPER_STOP"` (blocks any in-flight/next tick immediately).
  2. Remove the tagged line safely (handles empty crontab): `(crontab -l 2>/dev/null | grep -v '# upb-keeper-standalone' || true) | crontab -`.
  3. Verify `crontab -l` no longer lists `upb-keeper-standalone`.
  4. Keep `keeper_decisions.jsonl` and `keeper_cron.log` as audit history; remove `KEEPER_STOP` / `KEEPER_ATTENTION` / `keeper_state.json` only after confirming cron is clear.
  5. Confirm `docs/STANDALONE.md` matches the above verbatim before live install.

---

## 7. Summary Table & Verdict

| Item | Status | Severity | Evidence | Minimal Fix |
|---|---|---|---|---|
| `heartbeat.json` `RUNNING` latches `attention` forever after `qrecover.py` | **DEFECT** | **high** | `standalone/keeper.py` `decide()` (`hb.get("state") == "RUNNING"`); `queue_worker.py` only clears via `beat()` on running worker; `qrecover.py` does not touch `heartbeat.json`. | Make the attention message explicitly instruct clearing `heartbeat.json` (or manual worker start) once job death and queue recovery are confirmed, and document it in `docs/STANDALONE.md`. |
| Cron line drops `. env.sh` / `cd` errors, omits `PATH`, undated log | **DEFECT** | **high** | Prompt cron line: `&& ... >> "$UPB_RUNTIME/..."` only redirects command 3; default cron `PATH=/usr/bin:/bin`; `keeper.py` `print(f"{decision}: {detail}")` has no timestamp. | Set `SHELL=/bin/bash` + `PATH=...` in crontab, wrap `{ . env.sh && cd ... && keeper.py ...; } >> /ABS/RUNTIME/.../keeper_cron.log 2>&1`, and prefix `keeper.py` stdout with UTC timestamp. |
| Critical test gaps & 4 dead/tautological assertions | **MISSING TEST** | **high** | `tests/test_keeper.py`: `sleep 20 &` never runs (worker alive + queue idle); `wait_since` persistence in `act()` untested; pre-start `stop_file` re-check untested; `lock_held` test cannot distinguish read vs `flock`; `disk_usage` queue-mount untested. | Add targeted pure/CLI tests for: (1) `sleep 20 &` on `PENDING` queue with no worker (<5 s), (2) `wait_since` persisted & escalated across CLI ticks, (3) `KEEPER_STOP` created during `decide()`, (4) `lock_held` returning `False` on empty table while file is flocked, (5) mocked `disk_usage` low on queue mount only. |
| `os.chdir(HERE.parent)` before resolving relative CLI paths | **DEFECT** | **medium** | `standalone/keeper.py` `main()` calls `os.chdir(HERE.parent)` while `args.runtime`, `args.queue`, `args.machine_stop`, `args.proc_locks` are still relative. | Resolve `args.runtime`/`args.queue`/`args.proc_locks` and `os.path.abspath(args.machine_stop)` in `main()` before `os.chdir(HERE.parent)`. |
| Start budget resets on removal or `qretry` of a completed entry | **DEFECT** | **medium** | `standalone/keeper.py` `progress()` + `decide()` compare full-set hash `x[1] == fp`; contradicts rule #9 and `progress()` docstring. | Persist seen completed `(id, run_id)` pairs in `keeper_state.json` and reset budget only when a *new* `(id, run_id)` appears. |
| `act()` burns a start-budget slot if `KEEPER_STOP` appears during `decide()` | **DEFECT** | **low** | `standalone/keeper.py` `act()` calls `atomic_write` before re-checking `stop_file(args)`. | Re-check `stop_file(args)` before `atomic_write` (and optionally also inside `start_worker.sh`). |
| `start_worker.sh` missing `remain-on-exit off`, `KEEPER_STOP` check, and path check | **RISK** | **medium** | `standalone/start_worker.sh` unchanged from Review 1 (`tmux new-session`, hardcoded `$UPB_RUNTIME/queues/$NAME.json`). | Add `tmux set-option -t "=upb-$NAME" remain-on-exit off` on creation (and check `KEEPER_STOP`). |
| `lock_held()` matches `->` waiters; Btrfs/OverlayFS/NFS/namespace mismatch | **RISK** | **medium** | `standalone/keeper.py` `lock_held()`: `"FLOCK" in f and want in f`; `st_dev` vs `s_dev` mismatch on OverlayFS/Btrfs/NFS. | Tighten parser to `len(f) >= 6 and f[1] == "FLOCK" and f[5] == want`; run `@linux` tests on **both** target worker machines and document ext4/xfs host-FS requirement. |
| `load_state()` accepts `NaN`/`bool` for `wait_since` | **DEFECT** | **low** | `standalone/keeper.py` `load_state()` checks `isinstance(wait_since, (int, float))`; `NaN` prevents `WAIT_LIMIT_S` escalation. | Require `not isinstance(w, bool) and math.isfinite(w)`. |
| `docs/STANDALONE.md` not in bundle | **UNVERIFIED** | **low** | Referenced by `standalone/keeper.py`, omitted from review bundle. | Verify `docs/STANDALONE.md` matches the final CLI, cron line, disable/uninstall steps, and `heartbeat.json` recovery note. |

### Verdict

- **(a) Installing with `--dry-run` in cron for one night**: **GO WITH CHANGES**
  - *Minimal changes*:
    1. Use the corrected cron line from §6 (`SHELL=/bin/bash`, explicit `PATH`, outer `{ ...; } >> /ABS/RUNTIME/.../keeper_cron.log 2>&1`, with `--dry-run`).
    2. Prefix `keeper.py`'s stdout line with a UTC timestamp so `keeper_cron.log` confirms each 10-minute tick.
    3. Run the command once under `env -i PATH=/usr/bin:/bin /bin/bash -c '<cron command>'` (or the crontab `PATH`) and run the `@linux` tests on **both** worker machines to verify `/proc/locks` matches their filesystems.

- **(b) Installing LIVE**: **NO-GO** (until the minimal changes below land and are verified)
  - *Minimal changes required before going live*:
    1. All items from (a), plus remove `--dry-run` only after one clean dry-run night.
    2. Fix `os.chdir(HERE.parent)` path-resolution ordering in `main()`.
    3. Fix `progress()` / budget tracking so removing or `qretry`-ing a completed entry does not reset the start budget, and move the pre-start `stop_file(args)` check before `atomic_write` in `act()`.
    4. Clarify the `heartbeat.json` `RUNNING` attention message (how to clear after `qrecover.py`/`qstale.py` recovery) and reject non-finite/`bool` `wait_since` in `load_state()`.
    5. Tighten `lock_held()` to `len(f) >= 6 and f[1] == "FLOCK" and f[5] == want`.
    6. Set `remain-on-exit off` (and check `KEEPER_STOP`) in `standalone/start_worker.sh`.
    7. Replace the 4 dead/tautological assertions and add the 5 missing tests in `tests/test_keeper.py`, passing all tests (including `@linux`) on **both** worker machines.
    8. Review `docs/STANDALONE.md` ("Keeper" section) to verify the cron line, disable, uninstall, and recovery instructions match.

### What was NOT verified
- `docs/STANDALONE.md` and `config/local.env` (not included in the review bundle).
- Execution of `tests/test_keeper.py` (including `@linux` tests) on the second Linux worker machine, and live execution of `start_worker.sh` under cron's non-interactive environment.
