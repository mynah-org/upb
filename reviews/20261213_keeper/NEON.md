Confirmed: I can see `END-OF-BUNDLE-MARKER-7Q4` (bundle received intact, not truncated).

---

## Detailed Review (Questions 1–9)

### 1. Can two workers ever run on one queue because of the keeper?

**Short answer:** On a local filesystem where both workers target the same queue file and nothing unlinks `.worker.lock`, two `queue_worker.py` instances will **not** simultaneously enter the main loop because `queue_worker.py:acquire_singleton()` (`L125-137`, called at `L365`) enforces a kernel `LOCK_EX | LOCK_NB` on `<resolved-queue>.worker.lock` before touching the queue, and `tmux new-session -d -s "upb-$NAME"` is atomic in the tmux server. **However**, the interleavings contain three concrete race/config defects:

1. **Keeper vs starting worker — keeper's `lock_free()` can actively kill a starting worker (rc 3) and falsely report `"healthy"`:**
   - `queue_worker.py:main()` (`L365`) locks in order: **(1)** `<rt>/worker.lock`, **(2)** `<queue>.worker.lock`.
   - `keeper.py:decide()` (`L94`) probes in the **opposite** order using an **exclusive** lock (`LOCK_EX | LOCK_NB`, `L48-54`): **(1)** `<queue>.worker.lock`, **(2)** `<rt>/worker.lock`.
   - **Concrete interleaving:**
     - `T0`: Worker `W` starts, opens `<rt>/worker.lock`, acquires `LOCK_EX | LOCK_NB`, writes its PID.
     - `T1`: Keeper `K` runs `decide()` (`L94`), calls `lock_free(<queue>.worker.lock)`, acquires `LOCK_EX | LOCK_NB` on `<queue>.worker.lock`.
     - `T2` (while `K` is between `L50` and `L53`): `W` tries `flock(<queue>.worker.lock, LOCK_EX | LOCK_NB)` -> kernel returns `EWOULDBLOCK` (`OSError`) -> `W` prints `REFUSED: another queue worker holds ...` and calls `sys.exit(3)`.
     - `T3`: `K` releases `<queue>.worker.lock`, then calls `lock_free(<rt>/worker.lock)` while `W` is still flushing stderr/exiting -> returns `False` -> `K` concludes `("healthy", ...)` (prints healthy, writes nothing to `keeper_decisions.jsonl`, and deletes `KEEPER_ATTENTION` on `L175-176`).
     - `T4`: `W` exits 3, tmux session closes -> **no worker is running**, and `K` reported `"healthy"`. (The same collision also happens on `<rt>/worker.lock` alone if `K` probes it during the exact microsecond `W` calls `flock` on it.)
2. **Keeper vs manual `start_worker.sh` (or cron overlap):**
   - **Keeper vs keeper (same `--runtime`):** `keeper.py:main()` (`L151-155`) holds `LOCK_EX | LOCK_NB` on `<rt>/keeper.lock` until `main()` exits; `subprocess.run(..., pass_fds=())` (`L167`) does not leak the FD to children. A second keeper gets `EWOULDBLOCK` and exits 0.
   - **Keeper vs manual `start_worker.sh`:**
     - `T0`: Both `K` (`decide()` `L94-96`) and manual `start_worker.sh` (`L8`) see no lock and `tmux has-session` = rc 1.
     - `T1`: Both execute `tmux new-session -d -s "upb-$NAME" ...` (`start_worker.sh` `L9`). The tmux server serializes session creation: one succeeds, the other fails with `duplicate session: upb-$NAME` (rc 1, aborting `start_worker.sh` via `set -euo pipefail`).
     - `T2`: If `K`'s `start_worker.sh` loses the race, it exits rc 1 (or rc 0 with `session upb-$NAME exists` if it lost before `L8`), and `K` **ignores `r.returncode`** (`L167-168`), burns 1 of its 3 starts in `keeper_state.json`, logs `"start"`, and unlinks `KEEPER_ATTENTION`.
   - **Keeper vs manual `queue_worker.py` outside tmux (or different tmux name):** `K` sees no lock and no session, launches `start_worker.sh`; both workers race on `acquire_singleton()`; kernel `flock` ensures only one wins `<queue>.worker.lock`, and the loser exits rc 3 before touching the queue.
3. **Keeper vs exiting worker / hung tmux / path drift:**
   - **Exiting worker:** While locks are held -> `decide()` returns `"healthy"`. After locks drop while `tee`/tmux closes -> `session_exists` returns `True` -> `"wait"`. After tmux closes -> `"start"`. Safe against double-start.
   - **Hung tmux (`tmux has-session` hangs):** `subprocess.run(..., timeout=20)` (`L59`) raises `TimeoutExpired` -> `session_exists()` returns `None` -> `"attention"` (fails closed).
   - **Config/path drift between `keeper.py` and `start_worker.sh`:** `keeper.py` takes `--queue`, `--runtime`, `--name` independently (`L140-142`), whereas `start_worker.sh` (`L5-6`) derives `Q="$UPB_RUNTIME/queues/$NAME.json"` and `RT="$UPB_RUNTIME/worker/$NAME"` from `env.sh`. If those disagree (or `keeper.py` is run on two `--runtime` dirs pointing at the same queue), `keeper.py` checks locks/stops on one path while launching a worker on another (still stopped from double-running by `<queue>.worker.lock` if the queue matches, but it can launch a worker on a *different* queue that has `KEEPER_STOP` or orphans).

---

### 2. Can the keeper cause an entry to run twice, or a job to start while an orphaned job is still alive?

**Yes — concrete defect.**

1. **What a freshly started `queue_worker.py` does with an entry left `RUNNING`:**
   - `reconcile_dependencies()` (`queue_worker.py` `L298-323`): only transitions `PENDING -> BLOCKED` or `BLOCKED(origin="dependency") -> PENDING`. Because `WAITING = {"PENDING", "RUNNING", "HELD"}` (`L68`), a `RUNNING` entry is untouched and anything depending on it waits (`L287`).
   - `admission()` (`L339-358`): skips any entry with `status != "PENDING"` (`L344`). So the worker will **never re-run the `RUNNING` entry itself**, **BUT it WILL immediately admit and launch any other independent `PENDING` entry on the same GPU** while the `RUNNING` entry's orphaned child is still running!
2. **How `keeper.py` handles orphans — and the fatal gap:**
   - `keeper.py:decide()` (`L104-106`) **only** checks `[x["id"] for x in entries if x.get("status") == "RUNNING"]`.
   - It **never** calls `experiments/r9/qlive.py:alive_reasons(rt)` (which inspects `job.lock`, systemd scopes, and `/proc` process-group members of `child_pid` from `last_job.json`/`heartbeat.json`), and never inspects `heartbeat.json`.
3. **Case-by-case orphan analysis:**
   - *Worker died between marking `RUNNING` (`queue_worker.py` `L385-389`) and starting the child (`L207`), OR worker killed (`SIGKILL`/OOM) while child survived in its own session (`start_new_session=True`, `L207`) and queue untouched:* entry remains `RUNNING` -> `keeper.py` L104 catches it -> returns `"attention"` -> does not start.
   - *Worker killed while child survived, AND queue was edited/reverted/recovered prematurely (CRITICAL DEFECT):*
     - **Concrete scenario:**
       1. Worker `W` starts entry `A` (`status="RUNNING"`, writes `heartbeat.json` with `{"state": "RUNNING", "entry": "A", "child_pid": 41200}` at `L221`).
       2. `W` dies (`SIGKILL` / OOM / tmux killed); child session/pgid `41200` keeps running on the GPU (`start_new_session=True`, `close_fds=True` so `worker.lock` is released by the kernel).
       3. Someone edits the queue (resets `A` to `PENDING`, marks `A` `FAILED`, deletes `A`, or restores a pre-run queue snapshot) without checking `qlive.py`.
       4. Cron runs `keeper.py`: `lock_free` is `True`, `session_exists` is `False`, `orphans` (`status == "RUNNING"`) is `[]`, `admissible()` returns `"A"` (or independent entry `"B"`).
       5. **Keeper starts a new worker:** if `A` is `PENDING`, **`A` runs a second time concurrently** (duplicate training/generation, duplicate GPU-hour accounting, corrupted run/outputs); if `B` is `PENDING`, **`B` starts on the same GPU beside `41200`** (OOM / corrupted timing / failed job).
       6. Note that `qlive.alive_reasons(rt)` would have detected `group_members(41200)` in `/proc` from `heartbeat.json` and refused!
   - *Child left a background descendant alive after `bash -lc` exited 0/non-zero:* `queue_worker.py:run_command()` (`L223`) only calls `terminate_group(proc)` when `killed` is set (`TIMEOUT`/`RESOURCE_LIMIT`), not on normal child exit, and `beat()` (`L429`) clears `child_pid` to `None` in `heartbeat.json`. Neither `keeper.py` nor `qlive.py` (under v2 without `job.lock`/systemd scopes) catches a daemonized grandchild after `beat()` overwrote `heartbeat.json`.

---

### 3. Liveness failures (keeper should start the worker and never will — silently)

1. **`lock_free()` with `"a+"` (`keeper.py` `L46-54`):**
   - **Does it truncate or alter the holder text?** No. `"a+"` (`O_RDWR | O_CREAT | O_APPEND`) does not truncate and `lock_free()` writes nothing. (Side effect: creates empty 0-byte lock files if absent, even under `--dry-run`.)
   - **Can it make a starting worker fail with rc 3?** Yes (see Q1 interleaving).
   - **Can that repeat forever?** Not from a single 10-minute cron alone (after `start_worker.sh` finishes, the keeper exits and does not probe again for 10 minutes, long after `acquire_singleton()` finishes). It causes a 10-minute silent idle gap when colliding with an external start.
2. **What happens with the `tee` pipeline in `start_worker.sh` when the worker exits 3:**
   - `start_worker.sh` `L9`: `... queue_worker.py ... 2>&1 | tee -a $RT/keeper.log` (no `pipefail` inside tmux's subshell).
   - Worker writes `REFUSED:...` to stderr->stdout and exits 3 -> `tee` flushes the line, sees EOF, exits 0 -> tmux session `upb-$NAME` closes immediately (under `remain-on-exit off`).
   - `start_worker.sh` `L10`: `sleep 2; tmux has-session -t "=upb-$NAME" && echo ...` -> `has-session` returns 1, so `start_worker.sh` exits **rc 1** with empty output.
   - `keeper.py` `L167-168` **ignores `r.returncode != 0`**: leaves `decision = "start"`, logs `"start"` in `keeper_decisions.jsonl`, and **deletes `KEEPER_ATTENTION`** (`L175-176`).
3. **Four concrete permanent silent liveness failures (GPU sits idle forever, NO `KEEPER_ATTENTION`):**
   - **Liveness failure A — Persistent tmux session (`decision == "wait"` forever):**
     - *Concrete scenario:* User runs `tmux attach -t upb-standalone`, opens a second window (`Ctrl-b c`) to inspect logs, detaches. 8 hours later `queue_worker.py` expires normally; window 0 closes, window 1 keeps `upb-standalone` alive. (Identical failure if `~/.tmux.conf` sets `remain-on-exit on`, or if `tee` hangs.)
     - *Effect:* Every 10 min, `lock_free` is `True`, `session_exists` is `True` -> `decide()` returns `"wait"`. `L173` only writes `KEEPER_ATTENTION` for `decision == "attention"`. GPU stays idle forever with no alert.
   - **Liveness failure B — Blocking `QueueLock` wedges `keeper.lock` permanently:**
     - *Concrete scenario:* Any hung editor/script holds `<queue>.lock`. Keeper #1 acquires `keeper.lock` (`L153`), calls `read_queue()` (`L101`) -> `QW.QueueLock` (`queue_worker.py` `L117`) calls **blocking** `fcntl.flock(LOCK_EX)` with no timeout -> hangs forever holding `keeper.lock`.
     - *Effect:* Every subsequent 10-min cron tick hits `L154-155` (`OSError` on `keeper.lock` -> `return 0` with empty stdout, no log, no `KEEPER_ATTENTION`). Completely silent deadlock.
   - **Liveness failure C — Relative `requires[].queue` path under cron `cwd=$HOME`:**
     - *Concrete scenario:* Entry `B` has `"requires": [{"id": "X", "queue": "queues/other.json", "artifact_state": "READY"}]`. `start_worker.sh` runs `queue_worker.py` in `$UPB_REPO` (where `queues/other.json` exists), but cron runs `keeper.py` in `$HOME`. `load_queue("queues/other.json")` raises `FileNotFoundError`; `queue_worker.py:requirement_check()` (`L258-262`) catches it and returns `"WAIT"` (not an exception) -> `admissible()` returns `None` -> `decide()` returns `"idle"`.
     - *Effect:* `"idle"` is neither logged (`L171`) nor alerted (`L173`). GPU sits idle silently forever.
   - **Liveness failure D — Non-`EWOULDBLOCK` `OSError` on `lock_free()`:**
     - `L51-52`: `except OSError: return False` treats any `flock` error (e.g. `ENOLCK`) as `"healthy"` — silent, unlogged, deletes `KEEPER_ATTENTION`.

---

### 4. Start budget (`MAX_STARTS` within `WINDOW_S` while `done` is unchanged)

Code: `keeper.py` `L41-43`, `L116-129`, `L160-164`.

1. **Is counting `BLOCKED` as `FINAL` right? No.**
   - `FINAL = QW.TERMINAL | {...}` (`L43`) includes `"BLOCKED"` (and `"FAILED"`).
   - `BLOCKED` means an entry was **rejected before running** (preflight failure, `source_identity` failure, missing dep/requires, or propagated dependency block) — and dependency blocks are even **reversible** back to `PENDING` by `apply_reconciliation()`.
   - **Concrete defeat:** Queue has 10 `PENDING` entries whose `preflight` (or `source_identity`) fails, or 1 broken entry + 1 entry that crashes the worker. Worker starts, `admission`/`apply_reconciliation`/`preflight` flips 1 entry to `BLOCKED` (`done: 0 -> 1`), then worker crashes. Next tick sees `done = 1`, so `d == done` (`0 == 1`) is `False` -> `recent` is empty -> **start budget resets to 0 on every blocked entry** (and likewise on every immediate `FAILED` crash!).
2. **Other concrete defeats:**
   - **Removed or retried entries (`done` decreases):** Queue has 2 `PASS` + 1 `PENDING` (`done = 2`), 3 failed starts recorded (`[[t1, 2], [t2, 2], [t3, 2]]`). Operator archives 1 old `PASS` entry (or `qretry` resets a `FAILED` entry to `PENDING`): `done` becomes `1`. `d == done` (`2 == 1`) is `False` -> **budget resets immediately** without any progress. Worse, once one entry later finishes (`done` returns to `2` within 1h), the stale pre-retry `[t, 2]` records resurrect and prematurely block restarts.
   - **Corrupted `keeper_state.json` (fail-open + crash):**
     - If `keeper_state.json` contains `"{broken"` or `{"starts": "bad"}`, `load_state()` (`L124-129`) catches `ValueError` and returns `{}` -> **fails open** into `"start"`, and `main()` `L164` immediately overwrites the corrupt file with 1 entry, wiping both the budget and forensic evidence!
     - If `keeper_state.json` contains valid JSON with bad list items (e.g. `{"starts": ["x"]}` or `{"starts": [[123]]}` or `{"starts": [["bad", 0]]}`), `load_state()` returns it untouched and `L118` (`for t, d in ... if now - t < WINDOW_S`) raises an **uncaught `ValueError`/`TypeError`**.
   - **Clock changes:**
     - Clock steps **forward** by `>= 3600s`: `now - t < WINDOW_S` becomes `False` -> budget resets immediately.
     - Clock steps **backward** by `Δ` (e.g. NTP correcting a clock that was 4h fast): `now - t = -14400 < 3600` is `True` (no `0 <= now - t` check, and `L163` pruning `now - t < 24*3600` also keeps future timestamps!) -> starts stay counted for `Δ + 3600s`.
   - **Transient `read_queue()` error in `main()` `L160`:** `entries, _ = read_queue(args.queue); done = sum(... for x in entries or [])` silently records `[now, 0]` when `entries` is `None`, which never matches real `done > 0` -> start is not counted.
   - **No backoff & hourly `KEEPER_ATTENTION` flicker:** On a permanently broken worker (crashes on startup), starts fire at `0:00, 0:10, 0:20`; `0:30-0:50` report `"attention"`; at `1:00`, start #1 ages past `WINDOW_S`, so keeper runs start #4 **and `L175-176` deletes `KEEPER_ATTENTION` for 30 minutes out of every hour**, crash-looping 72 times/day forever!

---

### 5. `admissible()` side effects and divergence from `queue_worker.py`

Code: `keeper.py` `L79-84`; `queue_worker.py` `L249-358`.

1. **Side effects outside the copy:**
   - `apply_reconciliation(q, None)` (`L328-336`) mutates only `q` (which is a `copy.deepcopy(entries)`). No file, env, or global mutation.
   - `admission(q)` (`L339-358`) calls `requirement_check(r, local, other_cache)` (`L249-274`), which **reads external files** when `r.get("queue")` is set (`load_queue(qp)`, without taking `QueueLock` on `qp`). No writes, no global cache (`other_cache` is local).
2. **Concrete ways keeper's "admissible" can differ from the worker's:**
   - **Relative `requires[].queue` path + `cwd` mismatch:** `start_worker.sh` (`L9`) runs `cd $UPB_REPO && ... queue_worker.py`, whereas cron runs `keeper.py` with `cwd = $HOME`. Relative `req["queue"]` paths fail to open in `keeper.py` -> `requirement_check` returns `"WAIT"` -> keeper decides `"idle"` even though the worker would admit the entry (or vice versa if a stale file exists at that relative path under `$HOME`).
   - **Checkout/version skew:** `keeper.py` (`L38-39`) imports `queue_worker` from `keeper.py`'s own directory, while `start_worker.sh` (`L9`) runs `$UPB_REPO/standalone/queue_worker.py`. If cron invokes `keeper.py` from a different path than `$UPB_REPO`, `admissible()` and `FINAL` can differ from the launched worker.
   - **Multi-pass `admission` blocking edge case:** In `queue_worker.py` `L380-390`, `admission()` blocks entries with missing deps / failed `requires` and saves them as `BLOCKED`; on the next poll 10s later, another entry with `allow_dependency_status: ["BLOCKED"]` would become admissible, whereas `keeper.py`'s single-pass `admissible()` returns `None` (`"idle"`). (Rare, since `BLOCKED` is not in `DEFAULT_ALLOW`, but a real divergence.)

---

### 6. Stop files (`rt / "KEEPER_STOP"` and `rt.parent.parent / "KEEPER_STOP"`)

Code: `keeper.py` `L90-93`, `L157-167`.

1. **Silent loss of machine-wide stop mechanism on mis-set / relative / symlinked `--runtime`:**
   - `rt = Path(args.runtime)` is **not resolved** and hardcodes `rt.parent.parent / "KEEPER_STOP"`.
   - **Concrete scenarios:**
     - Relative `--runtime worker/standalone` (e.g. from `$UPB_RUNTIME`, or `--runtime ./standalone`): under cron (`cwd=$HOME`), `rt.parent.parent` is `.` (`$HOME`), NOT `$UPB_RUNTIME`. Operator touches `$UPB_RUNTIME/KEEPER_STOP` for maintenance -> keeper ignores it and starts the worker.
     - Symlinked `--runtime /home/u/active-rt` -> `/data/upb-runtime/worker/standalone`: `rt.parent.parent` is `/home`, missing `/data/upb-runtime/KEEPER_STOP`.
     - Alternative layout (e.g. `<upb-runtime>/<name>` or campaign `<evac>/worker-runtime/<lane>` as in `qlive.py` `L131`): `rt.parent.parent` checks the wrong directory with zero warning.
   - Also, `stop.exists()` returns `False` for a **broken symlink** (`KEEPER_STOP -> /nonexistent`).
2. **Race between a person creating `KEEPER_STOP` and a start in progress:**
   - **Concrete timing sequence:**
     - `T0`: Keeper checks `KEEPER_STOP` (`L91-93`) -> absent.
     - `T1` (`L96-116`): Keeper waits on `tmux has-session` and/or `QueueLock` (which can block for seconds if an editor or worker just touched the queue).
     - `T2`: Operator runs `touch $RT/KEEPER_STOP`.
     - `T3` (`L160-167`): `main()` **never re-checks `KEEPER_STOP`**, and neither `start_worker.sh` nor `queue_worker.py` checks `KEEPER_STOP`. Keeper launches `start_worker.sh`, starting a worker *after* the stop file already exists!

---

### 7. Failure handling — every exception path in `main()` and `decide()`

| Location | Trigger | Current behavior | Effect |
|---|---|---|---|
| `keeper.py` `L128` (`load_state`) | Corrupt `keeper_state.json` (`OSError`/`ValueError`) | Returns `{}` | **FAILS OPEN -> ENDS IN A START** (bypasses start budget, overwrites corrupt file at `L164`) |
| `keeper.py` `L160-161` (`main`) | `read_queue()` fails transiently after `decide()` | `err` ignored, `done = 0` | **FAILS OPEN -> ENDS IN A START** (records `[now, 0]`, uncounted against budget) |
| `keeper.py` `L167-168` (`main`) | `start_worker.sh` exits non-zero (rc 1, 127, etc.) | `r.returncode` unchecked | Treated as `"start"`, logs `"start"`, **deletes `KEEPER_ATTENTION`** |
| `keeper.py` `L48` (`lock_free`) | `open(path, "a+")` raises `OSError` (`EACCES`/`ENOSPC`/`EROFS`) | **Uncaught** (outside `try:` at `L49`) | Crashes exit 1 -> cron repeats silently forever, no `KEEPER_ATTENTION`, no jsonl |
| `keeper.py` `L51-52` (`lock_free`) | `flock` raises non-`EWOULDBLOCK` `OSError` (`ENOLCK`) | Returns `False` | Misreported as `"healthy"`, silent, deletes `KEEPER_ATTENTION` |
| `keeper.py` `L92` (`decide`) | `stop.exists()` raises `OSError` (`EACCES`/`EIO`) | **Uncaught** | Silent repeated cron crash, no record |
| `keeper.py` `L113` (`decide`) | `shutil.disk_usage(rt)` raises `OSError` (stale mount/EIO) | **Uncaught** | Silent repeated cron crash, no record |
| `keeper.py` `L118` & `L163` | `keeper_state.json` valid JSON with bad `starts` item (`["x"]`, `[["a", 1]]`) | **Uncaught `ValueError`/`TypeError`** | Silent repeated cron crash forever, no record |
| `keeper.py` `L144` (`main`) | `UPB_MIN_FREE_GB=""` or non-float in env | **Uncaught `ValueError`** | Silent repeated cron crash forever |
| `keeper.py` `L148-150` (`main`) | `args.queue` missing while `rt` exists | Returns 2, stderr only | No `keeper_decisions.jsonl`, no `KEEPER_ATTENTION` |
| `keeper.py` `L151` (`main`) | `open(rt / "keeper.lock", "a+")` raises `OSError` | **Uncaught** | Silent repeated cron crash forever |
| `keeper.py` `L154-155` (`main`) | `flock` on `keeper.lock` raises non-`EWOULDBLOCK` `OSError` | Returns 0 silently | Silent no-op forever |
| `keeper.py` `L164` (`main`) | `atomic_write(keeper_state.json)` raises `OSError` (ENOSPC) | **Uncaught** | Fails closed (no start), but silent repeated cron crash, no `KEEPER_ATTENTION` |
| `keeper.py` `L165` (`main`) | `shlex.split(args.start_cmd)` raises `ValueError` | **Uncaught** | Crash *after* recording start in `keeper_state.json`, no record |
| `keeper.py` `L172, L174, L176` | `record()` / `att.write_text()` / `att.unlink()` raises `OSError` (`ENOSPC`, `FileNotFoundError`) | **Uncaught** | Crash after start or loses `KEEPER_ATTENTION` |
| `keeper.py` `L96-98, L101-110, L169-170` | `session_exists` error, `read_queue` error, `admissible` error, `subprocess.run` exception | Caught -> `"attention"` | Properly fails closed (only paths that do) |

---

### 8. Tests (`tests/test_keeper.py`): Requirement Coverage, Surviving Mutations, Missing Scenarios

#### A. Requirement -> Test mapping
- **At most one active worker / no restart when healthy:** `test_a_healthy_worker_is_not_touched`, `test_a_running_worker_process_blocks_a_real_keeper_invocation`, `test_a_session_without_the_lock_or_an_unknown_session_state_is_not_a_start`.
- **Atomic locking:** `test_concurrent_keepers_only_one_decides` (pre-locked only, not a real race).
- **Restart when valid pending work exists:** `test_pending_work_and_no_worker_starts`, `test_end_to_end_start_is_recorded_before_it_runs_and_counted`.
- **Orphaned `RUNNING` records:** `test_an_orphan_running_entry_blocks_the_start_even_with_other_work` (queue flag only; no living-process / `qlive` test).
- **No queue mutation:** `test_the_queue_file_is_never_modified`.
- **Manual stop files:** `test_manual_stop_files_are_respected` (`decide()` only; no CLI test).
- **Disk & dependency gates:** `test_low_disk_is_not_a_start` (mocked `free_gb` only), `test_nothing_admissible_means_no_start`.
- **Fail closed on ambiguous state:** `test_unreadable_or_malformed_queue_fails_closed`, `test_missing_runtime_creates_nothing` (**anti-test**: `test_restarts_are_bounded...` `L98` explicitly asserts fail-**open** for corrupted `keeper_state.json`!).
- **Bounded retries:** `test_restarts_are_bounded_while_nothing_finishes_and_resume_after_progress`, `test_end_to_end_start_is_recorded_before_it_runs_and_counted`. (No backoff tested because none exists.)
- **Dry-run:** `test_dry_run_starts_nothing_and_records_no_start`.
- **Clear logs / disable / uninstall:** Only `keeper_decisions.jsonl` decision names and `KEEPER_ATTENTION` creation on budget exhaustion are checked; docs are not tested/verified.

#### B. Mutations of `standalone/keeper.py` that `tests/test_keeper.py` lets LIVE
*(Prompt checklist items that ARE caught: removing either lock test at `L94`, removing the orphan check `L104-106`, removing either stop-file path `L91`, removing the disk check `L114-115`, removing `d == done` `L118`, removing `and not args.dry_run` at `L159`.)*

**Mutations that SURVIVE all existing tests:**
1. **Moving `atomic_write(keeper_state.json)` (`L160-164`) to AFTER `subprocess.run(cmd)` (`L167`)** — despite the test's name (`test_end_to_end_start_is_recorded_before_it_runs_and_counted`), `--start-cmd` never inspects `keeper_state.json` during execution and never fails/times out!
2. **Replacing `FINAL` (`L43`) with `{"PASS"}`** — removing `FAIL`, `FAILED`, `INCONCLUSIVE`, `SKIPPED`, `COMPLETE_HISTORY`, `BLOCKED`, `COMPLETE*` all survive because tests only use `"PASS"`.
3. **Changing `d == done` (`L118`) to `d >= done`** — tests never decrease `done` (removal/`qretry`).
4. **Deleting `QW.apply_reconciliation(q, None)` (`L82`)** — no test has a dependency-`BLOCKED` entry whose dependency recovered.
5. **Deleting `copy.deepcopy(entries)` (`L81`)** — `test_the_queue_file_is_never_modified` only checks the disk file, not in-memory mutation of `entries`.
6. **Removing `and not args.dry_run` on `att.unlink()` (`L175`)** and removing `"(dry-run)"` tag (`L172`) — no test checks `KEEPER_ATTENTION` preservation or jsonl under `--dry-run`.
7. **Deleting `elif decision in ("healthy", "start") ... att.unlink()` (`L175-176`)** — nothing tests `KEEPER_ATTENTION` clearing.
8. **Deleting `if decision not in ("healthy", "idle"):` (`L171`)** — nothing tests that `healthy`/`idle` are omitted from `keeper_decisions.jsonl`.
9. **Breaking `session_exists()` (`L57-61`)**: removing the `=` exact-match prefix in `f"=upb-{name}"` (causes tmux prefix collisions!), removing `timeout=20`, or deleting `except (OSError, subprocess.SubprocessError)` all survive because the fake `tmux` ignores args and unit tests mock `session`.
10. **Breaking `shutil.disk_usage(rt).free / 2**30` (`L113`) or `UPB_MIN_FREE_GB` default (`L144`)** — all unit tests inject `free_gb`, all CLI tests pass `--min-free-gb 0`.
11. **Deleting `with QW.QueueLock(path):` (`L67`)** — nothing tests queue lock contention.
12. **Deleting `except Exception` around `admissible()` (`L109-110`)** and **`except (OSError, subprocess.SubprocessError)` around `subprocess.run()` (`L169-170`)** — never exercised.
13. **Deleting `pass_fds=()`, `timeout=120`, default `start_worker.sh` command (`L165-167`), and history pruning `[-50:]` / `24*3600` (`L163`)** — never exercised.
14. **Deleting `not os.path.isfile(args.queue)` (or `not rt.is_dir()`) at `L148`** — `test_missing_runtime_creates_nothing` passes both missing simultaneously.

#### C. Missing test scenarios
- **Normal expiry:** Real `queue_worker.py --max-runtime-s 2` finishing entry 1, exiting cleanly, then keeper restarting it to finish entry 2 without re-running entry 1.
- **Coordinator loss / minimal cron env:** Invoking with `env -i HOME=... PATH=/usr/bin:/bin` and `cwd=$HOME` (no repo cwd, no interactive shell vars).
- **Stale locks:** Stale `<rt>/worker.lock`, stale `keeper.lock`, and held `<queue>.lock` timeout.
- **Concurrent keepers:** Spawning >=4 real `keeper.py` processes concurrently against a slow `--start-cmd` (1–2s), asserting exactly 1 start.
- **Orphaned jobs:** Living child process group recorded in `heartbeat.json` with queue entry reset to `PENDING` or `FAILED` (`qlive` check); CLI verification of `KEEPER_ATTENTION` on orphan.
- **Exhausted budget & backoff:** `BLOCKED`/`FAILED` entries, pruned/`qretry`ed entries, corrupted `keeper_state.json` failing closed, malformed `starts` list elements, failing/timed-out `--start-cmd`, clock stepping backward, verifying `KEEPER_ATTENTION` is NOT cleared on retry failure or next-hour crash loop.
- **Manual stop:** CLI end-to-end test for both stop files, non-standard/relative/symlinked `--runtime`, broken symlink `KEEPER_STOP`, stop file created right before launch.
- **Queue/admission edge cases:** Dict-wrapped `{"entries": [...]}` queue, cross-queue `requires` (absolute and relative paths), dependency-`BLOCKED` entry unblocking via `apply_reconciliation`, `start_cmd` returning rc 1 / rc 3, stuck tmux session escalating from `"wait"` to `"attention"`.

---

### 9. Required Execution Validation on the Real Machine (Ordered) & NO-GO Criteria

Run **only after** fixing the defects below and re-reviewing. Validate in this exact order (Steps 1–2 use an isolated scratch queue/runtime `--name keeper-smoke` with no GPU jobs):

1. **Cron-environment parity check (read-only):**
   - Run under `env -i HOME="$HOME" USER="$USER" PATH="/usr/bin:/bin"` from `cwd=$HOME` sourcing `standalone/env.sh` and running `keeper.py --dry-run` against the **live** queue/runtime while the live worker is running.
   - Verify: exits 0, prints `healthy`, finds `tmux` on the exact same tmux server/socket as interactive shells, confirms `tmux show -gv remain-on-exit` is `off`, confirms resolved `queue`/`runtime`/`KEEPER_STOP` paths match `start_worker.sh`'s `env.sh` paths identically.
2. **Scratch-queue healthy & concurrency check (`keeper-smoke`, CPU-only sleep jobs):**
   - Start `start_worker.sh keeper-smoke` with a 20s sleep entry; run `keeper.py` 5 times during it -> must print `healthy`, leave `keeper_decisions.jsonl` untouched, and keep exactly 1 worker PID.
   - When idle with 1 `PENDING` entry, launch 5 simultaneous `keeper.py` processes -> exactly 1 starts the worker, entry runs exactly once (`runs/` has 1 directory).
3. **Normal `--max-runtime-s` expiry & restart:**
   - Start worker on `keeper-smoke` with `--max-runtime-s 5` and two 6s entries (`e1`, `e2` depending on `e1` `PASS`). Wait for worker to finish `e1` and exit cleanly (locks free, tmux session gone). Run `keeper.py` -> must start a fresh worker that runs `e2` to `PASS` without re-running `e1`.
4. **Lock-probe vs startup stress test:**
   - Loop `keeper.py` rapidly while repeatedly starting/stopping `start_worker.sh keeper-smoke` (20 cycles) -> verify zero `REFUSED: another queue worker holds` (rc 3) lines in `keeper.log`.
5. **Orphaned job tests (both queue-visible and queue-edited):**
   - Start a 60s sleep entry, `kill -9` the `queue_worker.py` PID (leaving the child process group alive).
   - (a) With entry still `RUNNING`: `keeper.py` must return `attention`, write `KEEPER_ATTENTION`, start nothing.
   - (b) Edit scratch queue to change entry `RUNNING -> PENDING` while the child is still alive: `keeper.py` must **still** return `attention` (via `qlive.alive_reasons`), start nothing, and NOT re-run the entry. Then kill the test child group cleanly.
6. **Manual stop, stuck tmux, disk gate, and failing start-cmd:**
   - Test per-queue and machine-wide `KEEPER_STOP` -> `stopped`, no start.
   - Create an empty tmux session `upb-keeper-smoke` (no worker) -> verify `"wait"` escalates to `"attention"` + `KEEPER_ATTENTION` after threshold.
   - Test `--min-free-gb 999999` -> `attention`, no start.
   - Test `--start-cmd "false"` -> immediate `attention`, `KEEPER_ATTENTION` written, start counted, backoff/cap stops restarts without clearing `KEEPER_ATTENTION`.
7. **Live one-shot supervised install:**
   - Install cron line, observe >= 2 live cron ticks (including at least 1 healthy tick and 1 supervised post-expiry restart), inspect `keeper_cron.log`, `keeper_decisions.jsonl`, `keeper.log`, `KEEPER_ATTENTION`, `tmux ls`, and `ps`.

**NO-GO triggers during validation:**
- `tmux has-session` fails to see a live worker's session under cron's `env -i` environment, or `remain-on-exit` is `on`.
- Even a single `REFUSED` (rc 3) caused by keeper lock probing, or a single duplicate job / start beside a living orphan.
- Any non-zero `start_worker.sh` exit logged as `"start"` or clearing `KEEPER_ATTENTION`.
- Any path mismatch between `keeper.py` and `start_worker.sh` (`env.sh`), any relative `requires[].queue` silently returning `"idle"`, any hang on `QueueLock`, or any Python traceback in `keeper_cron.log`.

---

## Summary Table

| Item | Status | Severity | Evidence | Minimal Fix |
|---|---|---|---|---|
| Orphan detection misses living child when queue has no `RUNNING` entry | **DEFECT** | **critical** | `standalone/keeper.py` `L104-106` only checks `status == "RUNNING"`; never calls `experiments/r9/qlive.py:alive_reasons()`. Edited/reverted queue starts duplicate job or second GPU job beside living orphan. | Call `qlive.alive_reasons(str(rt))` in `decide()` (fail closed to `"attention"` if non-empty or if check errors); also flag `heartbeat.json` `state == "RUNNING"` if `child_pid` absent. |
| `start_worker.sh` non-zero rc ignored and clears `KEEPER_ATTENTION` | **DEFECT** | **high** | `standalone/keeper.py` `L167-168, L175-176`; `standalone/start_worker.sh` `L9-10`. Worker rc 3 / `env.sh` error / duplicate tmux -> `start_worker.sh` exits 1 -> keeper logs `"start"` and unlinks `KEEPER_ATTENTION`. | Check `if r.returncode != 0: decision = "attention"`; only unlink `KEEPER_ATTENTION` on `"healthy"` (not on `"start"` before worker health is confirmed). |
| `lock_free()` takes `LOCK_EX` in reverse order of `acquire_singleton()` | **DEFECT** | **high** | `standalone/keeper.py` `L46-54, L94` vs `standalone/queue_worker.py` `L125-137, L365`. Probe briefly holds `LOCK_EX`, killing a starting worker (rc 3) and reporting `"healthy"`. | Inspect `/proc/locks` by `(st_dev, st_ino)` on Linux (read-only, zero interference); fallback `flock` in same order as `acquire_singleton`; add short bounded retry in `acquire_singleton()`; treat only `EAGAIN`/`EWOULDBLOCK` as held. |
| Start budget defeated (`BLOCKED`, `done` drop, corrupt state fail-open, clock skew, no backoff, hourly alert clear) | **DEFECT** | **high** | `standalone/keeper.py` `L43, L116-129, L160-164, L175-176`. `BLOCKED` in `FINAL`; `d == done` resets on removal/`qretry`; corrupt JSON returns `{}`; bad `starts` item crashes; no backoff -> 72 starts/day + clears `KEEPER_ATTENTION` every hour. | Exclude `BLOCKED` from progress; track a monotonic fingerprint of completed `(id, run_id)` (not raw count); fail closed on existing corrupt `keeper_state.json`; guard `now - t < 0`; add exponential backoff / hard cap that holds `KEEPER_ATTENTION` until progress or manual clear. |
| Blocking `QueueLock` can permanently wedge `keeper.lock` silently | **DEFECT** | **high** | `standalone/keeper.py` `L67, L151-155, L160`; `standalone/queue_worker.py` `L117`. Infinite block holds `keeper.lock`; subsequent cron ticks exit 0 silently. | Acquire `<queue>.lock` in `read_queue()` via `LOCK_NB` retry loop with bounded timeout (e.g. 10s) -> `"attention"` on timeout; fail closed on non-`EWOULDBLOCK` errors on `keeper.lock`. |
| Stuck tmux session causes silent permanent `"wait"` | **DEFECT** | **high** | `standalone/keeper.py` `L99-100, L173-174`; `standalone/start_worker.sh` `L9`. Extra window / `remain-on-exit on` / hung `tee` -> `"wait"` forever, no `KEEPER_ATTENTION`. | Persist `"wait"` start timestamp in `keeper_state.json`; escalate to `"attention"` after e.g. 20 minutes without a worker lock; explicitly set `remain-on-exit off` on session creation. |
| Uncaught exceptions & second fail-open path in `main()`/`decide()` | **DEFECT** | **high** | `standalone/keeper.py` `L48, L92, L113, L118, L144, L151, L160-165, L172-176`. `main()` `L160` ignores `read_queue` error and starts with `done=0`; `open()` in `lock_free`, `disk_usage`, `atomic_write`, `record`, `att.unlink` uncaught. | Reuse `done`/progress from `decide()` instead of re-reading queue in `main()`; catch `OSError` in `lock_free()` -> `None` -> `"attention"`; wrap `main()` body in fail-closed handler that records/alerts best-effort; use `att.unlink(missing_ok=True)`. |
| `rt.parent.parent / "KEEPER_STOP"` brittle + stop-file TOCTOU race | **DEFECT** | **medium** | `standalone/keeper.py` `L90-93, L159-167`. Unresolved path fails silently on relative/symlink/non-standard `--runtime`; broken symlink ignored; no re-check before `start_worker.sh`. | Resolve `rt`; add explicit `--machine-stop` (or read `UPB_RUNTIME`); check `exists() or is_symlink()`; re-check stop files right before invoking `start_worker.sh` (and inside `start_worker.sh`). |
| `admissible()` diverges on relative `requires[].queue` under cron `cwd=$HOME` | **DEFECT** | **medium** | `standalone/keeper.py` `L79-84`; `standalone/queue_worker.py` `L255-262`; `standalone/start_worker.sh` `L9`. Unreadable relative queue returns `"WAIT"` -> silent `"idle"`. | Run `keeper.py` from `$UPB_REPO` in cron (and/or add `--repo` / `chdir` to repo root). |
| Path/config drift between `keeper.py` CLI args and `start_worker.sh` (`env.sh`) | **RISK** | **medium** | `standalone/keeper.py` `L140-143, L165`; `standalone/start_worker.sh` `L5-6`. Independent paths can diverge silently. | Source `standalone/env.sh` in the cron entry to derive all paths from one source of truth, and/or have `start_worker.sh` accept explicit `--queue`/`--runtime` or assert match. |
| `disk_usage(rt)` only checks runtime mount; `--dry-run` creates lock files | **RISK** | **low** | `standalone/keeper.py` `L48, L67, L113`. Separate mount for queue/training unchecked; `"a+"` creates 0-byte locks even on `--dry-run`. | Check `min` free space across `rt` and `Path(args.queue).parent`; skip creating non-existent lock files in `lock_free()` (non-existent file cannot be locked). |
| `tests/test_keeper.py` misses critical mutations & scenarios | **MISSING TEST** | **high** | 14 surviving mutations (incl. recording before start, `FINAL` set, `apply_reconciliation`, `=upb-`, `start_cmd` failure, `KEEPER_ATTENTION` lifecycle); asserts fail-open on corrupt state (`L98`). | Flip corrupt-state test to fail-closed; add mutation-killing unit tests and subprocess integration tests (normal expiry, `qlive` orphan, concurrent race, failing `start_cmd`, relative `requires`). |
| `docs/STANDALONE.md` ("Keeper" disable/uninstall docs) not in bundle | **RISK** | **low** | Referenced in `standalone/keeper.py` `L23`, absent from review bundle. | Verify `docs/STANDALONE.md` matches the final CLI, cron line, stop-file semantics, and uninstall steps before GO. |

---

## Verdict

**NO-GO** for installing the current revision on a 10-minute cron.

It must not be installed until the critical and high defects above are fixed (`qlive.alive_reasons()` orphan guard, non-zero `start_worker.sh` rc handling, non-interfering lock probing + lock ordering, fail-closed & non-defeatable start budget with backoff and latched `KEEPER_ATTENTION`, bounded-timeout `QueueLock`, `"wait"` timeout escalation, top-level fail-closed error handling, stop-file resolution/re-check, and mutation-killing tests), independently re-reviewed, and passed through Steps 1–7 of the on-machine execution validation.

---

### Cron Line and Uninstall Procedure I Would Accept (Post-Fix & Post-Validation)

**Cron entry** (replace `/ABS/PATH/TO/UPB_REPO` with the machine's actual checkout path; do not commit host-specific paths):
```cron
SHELL=/bin/bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
*/10 * * * * . /ABS/PATH/TO/UPB_REPO/standalone/env.sh && cd "$UPB_REPO" && "$UPB_PY" standalone/keeper.py --queue "$UPB_RUNTIME/queues/standalone.json" --runtime "$UPB_RUNTIME/worker/standalone" --name standalone --machine-stop "$UPB_RUNTIME/KEEPER_STOP" >> "$UPB_RUNTIME/worker/standalone/keeper_cron.log" 2>&1 # upb-keeper-standalone
```
*(Sourcing `env.sh` and `cd "$UPB_REPO"` guarantees identical `PATH`, `UPB_PY`, `UPB_MIN_FREE_GB`, `cwd`, queue path, and runtime path between `keeper.py` and `start_worker.sh`; redirecting to `keeper_cron.log` keeps cron output separate from the worker's `keeper.log` and preserves any stderr diagnostics.)*

**Disable (pause / maintenance):**
1. One queue: `touch "$UPB_RUNTIME/worker/standalone/KEEPER_STOP"` (or whole machine: `touch "$UPB_RUNTIME/KEEPER_STOP"`).
2. Wait 5 seconds, then verify no worker started concurrently: `tmux has-session -t "=upb-standalone" && echo "session active"` and `ps -ef | grep '[q]ueue_worker.py'`. (If a worker is already running, let its current job finish or stop it intentionally; the keeper will not restart it while `KEEPER_STOP` exists.)
3. Resume only when the operator removes `KEEPER_STOP`.

**Uninstall (permanent):**
1. Pause first so a mid-uninstall cron tick cannot start a worker:
   `touch "$UPB_RUNTIME/worker/standalone/KEEPER_STOP"`
2. Remove the tagged cron line and verify it is gone:
   ```bash
   crontab -l | grep -v '# upb-keeper-standalone' | crontab -
   crontab -l | grep -F 'keeper.py' || echo "uninstalled"
   ```
3. Confirm no in-flight keeper remains:
   `ps -ef | grep '[k]eeper.py' || echo "no keeper running"`
4. Keep `keeper_decisions.jsonl` and `keeper_cron.log` intact as provenance/audit logs (never delete evidence); remove `KEEPER_STOP` / `KEEPER_ATTENTION` once maintenance is complete.

---

### What Was Not Verified
- `standalone/env.sh` and `docs/STANDALONE.md` were not included in the review bundle, so `env.sh`'s cron-safety (e.g., `PATH`, `UPB_PY`, `upb_commit`, `UPB_MIN_FREE_GB`, unbound variables under `set -u`) and the documented disable/uninstall instructions were not inspected.
- No tests or commands were executed in this review (code-only audit of the provided bundle); all runtime behaviors on the actual DGX machines remain unverified until the execution checklist in Section 9 is run.
