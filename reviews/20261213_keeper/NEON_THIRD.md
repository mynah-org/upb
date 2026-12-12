Confirmed: `END-OF-BUNDLE-MARKER-7Q4` is visible; the full bundle was received without truncation.

---

## 1. Status of Review 2's 8 Required Changes & 10-Row Table

### The 8 Required Changes before Live Installation

| # | Required Change (Review 2) | Status | Code Location & Concrete Scenario (where not CLOSED) |
|---|---|---|---|
| 1 | Cron wrapper (`PATH`, outer redirection, `--dry-run`, `env -i` check, `@linux` on both hosts) + UTC timestamp on `keeper.py` stdout | **PARTLY** | `standalone/keeper.py` `main()` UTC prefix is **closed**. `standalone/keeper_cron.sh` has 4 concrete defects: (i) `$HERE/../keeper_cron.$NAME.log` resolves to `<checkout>/keeper_cron.$NAME.log` (inside the git repo, off by one `..` from the comment) and `>>` on `. "$HERE/env.sh"` creates/touches that untracked file inside the checkout on **every healthy tick**; (ii) `if [[ "${1:-}" == --dry-run ]]` silently ignores `--dry-run` when passed after `NAME` (`keeper_cron.sh myqueue --dry-run` runs **LIVE**); (iii) `cd "$UPB_REPO" && "$UPB_PY" ... >> "$RT/keeper_cron.log" 2>&1` does not redirect `cd` failures; (iv) `exit 0` on `env.sh`/missing-`$RT` failures writes only to the undocumented fallback log and suppresses cron failure reporting. |
| 2 | Fix `os.chdir(HERE.parent)` path-resolution ordering in `main()` | **CLOSED** | `standalone/keeper.py` `main()`: `args.runtime`, `args.queue`, `args.proc_locks`, and `args.machine_stop` are all made absolute before `os.chdir(HERE.parent)`. (`abspath` is rightly used for `machine_stop` so broken symlinks remain detectable.) |
| 3 | Fix start-budget reset on remove/`qretry` + move pre-start `stop_file` check before `atomic_write` | **CLOSED** | `standalone/keeper.py` `completed()`, `load_state()`, `decide()`, `act()`: `seen` stores digests of completed `(id, run_id)` pairs and only `set(done) - set(state["seen"])` resets `starts`; `act()` checks `stop_file(args)` before mutating `state["starts"]` or calling `QW.atomic_write`. |
| 4 | Clarify `heartbeat.json` `RUNNING` attention message + reject non-finite/`bool` `wait_since` | **CLOSED** | `standalone/keeper.py` `decide()` (`hb.get("state") == "RUNNING"` message explicitly orders confirm dead -> `qrecover.py`/`qstale.py` -> THEN move `heartbeat.json` aside) and `load_state()` (`num(v)` requires `not isinstance(v, bool) and math.isfinite(v)` for both `starts` and `wait_since`). |
| 5 | Tighten `lock_held()` to `len(f) >= 6 and f[1] == "FLOCK" and f[5] == want` + verify ext FS on both workers | **CLOSED** | `standalone/keeper.py` `lock_held()`; `@linux` tests pass on both ext workers; ext + `remain-on-exit off` documented in `docs/STANDALONE.md`. |
| 6 | Set `remain-on-exit off` (and check `KEEPER_STOP`) in `standalone/start_worker.sh` | **PARTLY** | `standalone/start_worker.sh` adds `tmux set-option -t "=upb-$NAME" remain-on-exit off` (should use `-w` for tmux <3.0 portability, though global is already `off` on both hosts). `KEEPER_STOP` was **not** added. On reflection, omitting `KEEPER_STOP` from `start_worker.sh` is **actually better** and I waive it: `start_worker.sh` is also the operator's manual launcher, so checking `KEEPER_STOP` there would block manual worker starts during a keeper pause, while `keeper.py` already re-checks `stop_file()` immediately before `subprocess.run`. |
| 7 | Fix 4 dead/tautological assertions + add 5 missing tests in `tests/test_keeper.py`, pass all on both hosts | **PARTLY** | All 4 dead assertions and all 5 missing tests from Review 2 are fixed and pass on both hosts. However, `standalone/keeper_cron.sh` has **zero** tests (letting the 4 defects in #1 slip through), the new `test_relative_paths...` is dead on `--proc-locks` (no `.worker.lock` file exists so `proc_locks` is never opened), and several concrete mutations still survive (§4). |
| 8 | Verify `docs/STANDALONE.md` ("Keeper" section) matches code | **PARTLY** | Mostly matches, but omits the fallback log and `keeper_start.out`, omits that `KEEPER_ATTENTION` persists until a `healthy` round (not cleared by `start` or `idle`), and has minor tired-operator pitfalls (§5). |

### Review 2's 10-Row Table Mapping

1. `heartbeat.json` `RUNNING` latches `attention` forever -> **CLOSED** (`keeper.py` `decide()`, `docs/STANDALONE.md`).
2. Cron line drops `. env.sh`/`cd` errors, omits `PATH`, undated log -> **PARTLY** (timestamp + `PATH` closed; `keeper_cron.sh` still has unredirected `cd`, repo-polluting fallback log path, and `--dry-run` arg-order bug).
3. Critical test gaps & 4 dead/tautological assertions -> **PARTLY** (the 4+5 Review 2 items are closed; `keeper_cron.sh` untested + new `--proc-locks` dead assertion + surviving mutations in §4).
4. `os.chdir(HERE.parent)` before resolving relative CLI paths -> **CLOSED** (`keeper.py` `main()`).
5. Start budget resets on removal or `qretry` of a completed entry -> **CLOSED** (`keeper.py` `completed()`/`decide()`).
6. `act()` burns a start-budget slot if `KEEPER_STOP` appears during `decide()` -> **CLOSED** (`keeper.py` `act()`).
7. `start_worker.sh` missing `remain-on-exit off`, `KEEPER_STOP`, path check -> **PARTLY** (`remain-on-exit off` added without `-w`; `KEEPER_STOP` waived for manual-start usability; paths match `keeper_cron.sh`).
8. `lock_held()` matches `->` waiters; FS mismatch -> **CLOSED** (`keeper.py` `lock_held()`, `@linux` on both ext workers, documented).
9. `load_state()` accepts `NaN`/`bool` for `wait_since` -> **CLOSED** (`keeper.py` `load_state()`).
10. `docs/STANDALONE.md` unverified -> **PARTLY** (reviewed here; minor gaps in §5).

---

## 2. New Defects & Edge-Case Analysis of the Corrections

### A. Start budget (`seen`, `starts`, `_dirty`, crash, dry-run)
- **Can it be defeated (infinite starts without progress)?**
  - Removing or `qretry`-ing completed entries cannot defeat it (`set(done) - set(state["seen"])` is empty and `seen` is monotonic via set union).
  - A `WORKER_EXCEPTION` inside `queue_worker.py` sets `run_id = None`, so `completed()` excludes it (`if x.get("status") in RAN and x.get("run_id")`).
  - Note: `FAILED` is in `RAN`, so if a queue has *N* independent `PENDING` entries and a broken environment causes every entry to fail with a new `run_id` while the worker also dies after each entry, each `FAILED` entry counts as a completed run and resets the budget. That is an explicit design choice (the worker is making queue progress rather than failing to start), not a new defect.
- **First run with empty state and long queue history:** Safe. On the first live `start`, `seen` is seeded with all historical `completed(entries)` digests, `starts` becomes `[now]`, and both are atomically written before `subprocess.run`. Round 2 sees no new digests, so `starts` increments to 2, then 3, then `attention`.
- **Can it latch wrongly?**
  - *Minor conservative edge case*: `completed(entries)` is only evaluated when `nxt is not None`. If an entry finishes (`ran("e2")`), the queue becomes `idle` (so keeper returns `idle` without updating `seen` or clearing `starts`), and an operator **deletes `e2` from the queue** before adding `e3`, then `e2`'s completion is never observed and `starts` stays at its pre-`e2` count. This fails safe (conservative `attention`, never false start).
- **`seen` growth:** Unbounded, but negligible in practice (~22 bytes per completed run in JSON; 10,000 runs ≈ 220 KB, only written on `start` or `wait_since` transitions, never on `healthy`/`idle`).
- **State written only when `_dirty`:**
  - Every `decide()` path that sets `_dirty = True` is either non-`start` (written in `act()` when `not args.dry_run`) or `start` (written in `act()` with the new start timestamp).
  - If `decision == "start"` is aborted by the pre-start `stop_file(args)` check (or `shlex.split` error), `_dirty` changes (`wait_since=0` or new `seen`) are not written; harmless because the next unstopped round recomputes them identically from the queue and session state.
- **Crash between `atomic_write(keeper_state.json)` and `subprocess.run(cmd)`:** Fail-closed. At most 1 of 3 start slots is lost (worst case: early `attention`, never exceeds `MAX_STARTS`). Writing *after* `subprocess.run` would allow a crash/kill during a broken start command to loop forever.
- **Dry-run never persisting `seen` vs never persisting `wait_since`:**
  - Not persisting `seen` in `--dry-run` is **fine**: the first live `start` seeds `seen` from the queue at switchover time.
  - **Subtle dry-run blind spot (`wait_since`)**: Because `--dry-run` never writes `keeper_state.json`, a stuck tmux session without a worker lock resets `since = now` on every tick and logs `wait` **forever** without ever escalating to `attention`. (Therefore §6(c) must reject switchover if consecutive `wait` lines appear in the dry-run log.)
- **Dead code residue:** `decide()` still documents and returns a 4th tuple element `fingerprint` that is always `None` (`fp` unused in `act()`).

### B. `heartbeat.json` `RUNNING` rule (manual move aside)
- **Is requiring a manual move aside the right trade?** **Yes.**
  - `standalone/queue_worker.py` is `safeguards v2`: it does **not** create `job.lock`, `last_job.json`, or systemd scopes (`qlive.py` can only inspect `heartbeat.json`'s `child_pid` process group). If a crashed job spawned a detached grandchild (`setsid`), `qlive.group_members()` sees nothing; `heartbeat.json == RUNNING` is the remaining fail-closed barrier against restarting beside an orphan or after a casual manual queue edit back to `PENDING`.
  - Normal worker expiry (`max_runtime_s`) always ends with `beat("IDLE")`, so this only fires on abnormal worker death mid-job (which already requires manual `qrecover.py`/`qstale.py`).
  - Both the attention message and `docs/STANDALONE.md` specify the critical order: run `qlive.py` and `qrecover.py`/`qstale.py` **before** moving `heartbeat.json` aside (moving it first strips `child_pid` from `qlive.death_evidence()`).

### C. `standalone/keeper_cron.sh`
1. **Fallback log path bug (medium):** `HERE` is `<checkout>/standalone`, so `$HERE/..` is `<checkout>` (the git repository root), **not** `<checkout>/..` as the header comment claims. Worse, `if ! . "$HERE/env.sh" >> "$HERE/../keeper_cron.$NAME.log" 2>&1` opens and creates a 0-byte `keeper_cron.standalone.log` **inside the git checkout on every healthy 10-minute tick**. (Capture `env.sh` output into a variable or write only on error to `"$HERE/../../keeper_cron.$NAME.log"` or `"/tmp/upb-keeper_cron.$NAME.log"`.)
2. **Argument-order footgun & unvalidated `NAME` (high):**
   ```bash
   DRY=(); if [[ "${1:-}" == --dry-run ]]; then DRY=(--dry-run); shift; fi
   NAME=${1:-standalone}
   ```
   - `keeper_cron.sh standalone --dry-run` silently ignores `$2` (`--dry-run`) and executes **LIVE**!
   - `keeper_cron.sh --dryrun` (typo) sets `NAME="--dryrun"`.
   - Extra arguments (`keeper_cron.sh q1 q2`) are silently ignored.
   - `NAME` containing `/` breaks the fallback log filename; `NAME` with spaces/metacharacters breaks unquoted `$NAME` in `start_worker.sh`'s `tmux new-session` command string. Validate `NAME` (`^[A-Za-z0-9._-]+$`), parse `--dry-run` in any position, and reject unknown/extra args.
3. **Unredirected `cd "$UPB_REPO"` (medium):** On the final line, `>> "$RT/keeper_cron.log" 2>&1` redirects only `"$UPB_PY" ...`, not `cd "$UPB_REPO"`. If `config/local.env` overrides `UPB_REPO` to a stale path, `cd` fails without logging to `keeper_cron.log`. Wrap `{ cd "$UPB_REPO" && "$UPB_PY" ...; } >> "$RT/keeper_cron.log" 2>&1`.
4. **`exit 0` on failures (low/medium):** Exiting 0 on `env.sh` failure or missing `$RT` suppresses cron's non-zero failure signal while writing only to the undocumented fallback log (never touching `keeper_cron.log` or `KEEPER_ATTENTION`). Exiting non-zero (after logging a dated line to the fallback log) lets cron mail/syslog surface wrapper breakage too.
5. **Checkout moved:** Cron invokes `/bin/bash /OLD/PATH/.../keeper_cron.sh`, which fails before the script runs (stderr goes to cron, `keeper_cron.log` simply stops receiving 10-minute timestamps). Acceptable if operators know a stale `keeper_cron.log` means cron/wrapper stopped running.
6. **Two `NAME`s:** Per-queue paths (`$RT`, `$Q`, `keeper.lock`, `=upb-$NAME`, `keeper_cron.$NAME.log`) are isolated and share `--machine-stop "$UPB_RUNTIME/KEEPER_STOP"`. Note two operational points: (a) each cron line needs its own tag (`# upb-keeper-<NAME>`) so uninstalling one does not delete the other; (b) `keeper.py` has no cross-queue GPU lock, so running two live keepers on one single-GPU machine would violate one-GPU-job-per-machine if both queues have work.
7. **Missing `set -u` and `"${DRY[@]}"` on old bash:** Because `set -u` is *not* set, `"${DRY[@]}"` with `DRY=()` does **not** error even on bash < 4.4. If `set -u` is added (recommended for catching unset vars), write `${DRY[@]+"${DRY[@]}"}` so it remains safe on all bash versions.
8. **Quoting:** `HERE`, `"$HERE/env.sh"`, `"$RT"`, `"$UPB_REPO"`, `"$UPB_PY"`, `"$NAME"` are all properly double-quoted in `keeper_cron.sh`. (In `standalone/start_worker.sh`, variables inside the double-quoted tmux command string remain unquoted — safe only when `$UPB_REPO`, `$UPB_PY`, `$UPB_RUNTIME`, and `$NAME` contain no spaces or shell metacharacters.)

---

## 3. Can Anything Reach `subprocess.run(start)` Without All 9 Conditions Holding?

- **Inside `standalone/keeper.py`: No.** There is a single `subprocess.run(cmd, ...)` call in `act()`, reachable only after `main()` holds `LOCK_EX | LOCK_NB` on `rt/keeper.lock` (1), resolves paths and chdirs to `HERE.parent`, and `decide()` confirms in one round: no stop file (2), both worker locks `False` in `/proc/locks` (3), no tmux session (4), `qlive.alive_reasons == []` and `heartbeat.json` valid & `!= RUNNING` (5), queue readable/valid with no `RUNNING` entries (6), `admissible()` non-`None` on a copy (7), `min(disk_usage(rt), disk_usage(queue.parent)) >= min_free_gb` with `NaN`/non-numeric failing closed (8), and `len(starts) < MAX_STARTS` (9), followed by `act()` re-checking `stop_file(args)` (2) and recording the start before `subprocess.run`.
- **Inherent TOCTOU window (mitigated):** Between steps 3–8 and `start_worker.sh`, a manual start could race; `start_worker.sh` (`tmux has-session`) and `queue_worker.py` (`acquire_singleton` -> exit 3 `REFUSED`) prevent duplicate workers. Between `act()`'s stop re-check and `start_worker.sh` is a few-millisecond window.
- **Wrapper layer caveat:** `keeper_cron.sh standalone --dry-run` silently drops `--dry-run` and runs live — not bypassing the 9 conditions, but bypassing the operator's `--dry-run` intent.

---

## 4. Tests & Surviving Mutations (`tests/test_keeper.py`)

### Review 2 "Cannot Fail" Tests — Fixed Status
- `sleep 20 &` start command: **Fixed** — now runs on a `PENDING` queue with no worker and asserts `start:` in `< 8 s`.
- `lock_held` read-only vs `flock`: **Fixed** — holds a real `LOCK_EX` while passing an empty table and asserts `False`, plus tests `-> FLOCK` waiter, POSIX lock, wrong device, and key-in-PID column.
- `wait_since` persistence & escalation across CLI rounds: **Fixed** — runs real CLI ticks with `tmux_rc=0` -> `wait:` -> aged state -> `attention:` -> `tmux_rc=1` -> `start:` + `wait_since == 0`.
- Pre-start `stop_file` check in `act()`: **Fixed** — proves `KEEPER_STOP` created during `decide()` returns `stopped` with neither `started.txt` nor `keeper_state.json` written, and removing it starts.
- Low disk on queue mount only: **Fixed** — mocked `disk_usage` returns 5 GiB on `qdir` and 500 GiB on `rt`.

### Tautological / Partially Dead New Test
- **`test_relative_paths_keep_their_meaning_after_the_change_of_directory`**: The `--queue`, `--runtime`, and `--machine-stop` checks are real, **but `--proc-locks table` cannot fail** because neither `worker.lock` nor `standalone.json.worker.lock` exists, so `lock_held()` returns `False` on `FileNotFoundError` before ever opening `args.proc_locks`. Create `(rt / "worker.lock").write_text("")` in that test so relative `--proc-locks` is actually opened.

### Concrete Mutations That Still Survive All 30 Tests
1. **`keeper.py` `decide()` (`healthy` branch):** Delete `if state is not None and state.get("wait_since"): state["wait_since"] = 0; state["_dirty"] = True`. *Impact:* a stale `wait_since` from an earlier slow start is never cleared when the worker becomes healthy, causing an immediate false `attention` on the next normal restart.
2. **`keeper.py` `main()`:** Remove `os.path.abspath(args.proc_locks)`. *Survives* because `test_relative_paths...` has no lock file.
3. **`keeper.py` `act()`:** Change `if dirty and not args.dry_run and decision != "start":` to `if dirty and decision != "start":`. *Impact:* `--dry-run` mutates `keeper_state.json` on a `wait` round.
4. **`keeper.py` `main()`:** Move `if decision == "attention": att.write_text(...)` outside `if not args.dry_run:`. *Impact:* `--dry-run` creates `KEEPER_ATTENTION`.
5. **`keeper.py` `decide()` (`seen` update):** Change `set(state["seen"]) | set(done)` to `set(done)`. *Impact:* previously seen digests dropped when pruned from queue, allowing re-inserted old runs to reset the budget.
6. **`keeper.py` `decide()` (`disk_usage`):** Change `(rt, Path(args.queue).resolve().parent)` to `(Path(args.queue).resolve().parent,)` (dropping `rt`). *Survives* because only queue-low/rt-high is mocked, not rt-low/queue-high.
7. **`keeper.py` `decide()` (`heartbeat.json`):** Delete `if not isinstance(hb, dict): raise ValueError(...)`. *Survives* because only invalid JSON (`"{broken"`) is tested, not `"[]"`/`"null"`.
8. **`standalone/keeper_cron.sh` (entire script):** Zero automated tests — all 4 defects in §1/§2C survive.

---

## 5. `docs/STANDALONE.md` ("Keeper" Section) Review

Matches the code on: cron cadence/wrapper invocation, `KEEPER_STOP` queue & machine paths, dead-job recovery sequence (`qlive.py` -> `qrecover.py`/`qstale.py` -> THEN move `heartbeat.json` aside), 3-start reset via moving `keeper_state.json` aside, and ext/`remain-on-exit off` preconditions.

### What a Tired Operator Would Get Wrong
1. **Unset `$UPB_RUNTIME` in a fresh SSH shell:** Every command uses `$UPB_RUNTIME/...` without reminding `. standalone/env.sh` first. (Luckily `touch /KEEPER_STOP` fails with permission denied rather than creating a wrong file, but it slows down a 3 AM response.)
2. **Undocumented fallback log & `keeper_start.out`:** If `env.sh` fails or `$RT` is missing, `keeper_cron.log` stops updating and `KEEPER_ATTENTION` is not created; the doc never tells the operator where the fallback log is. Under "After three starts", if `start_worker.sh` itself failed before launching the worker, `keeper.log` has nothing — the error is in `$UPB_RUNTIME/worker/standalone/keeper_start.out` (and truncated in `keeper_decisions.jsonl`), which isn't mentioned.
3. **`KEEPER_ATTENTION` after recovery:** After moving `heartbeat.json` aside (or fixing a 3-start stop), `KEEPER_ATTENTION` is **not** removed on `start` (takes up to 20 min for a `healthy` round) and is **never** removed if the queue is now `idle`. A tired operator checking `ls KEEPER_ATTENTION` right after recovery will think the fix failed unless told to check `keeper_cron.log` and remove `KEEPER_ATTENTION` manually if the queue is `idle`.
4. **Relative names in recovery steps:** "move `heartbeat.json` aside" / "move `keeper_state.json` aside" don't repeat the `$UPB_RUNTIME/worker/standalone/` path or an example target name (e.g. `mv ... heartbeat.json.recovered-$(date -u +%Y%m%dT%H%M%SZ)`), risking someone deleting evidence (`rm`) instead of moving it aside, or moving `heartbeat.json` *before* running `qrecover.py`.
5. **`--dry-run` placement & multi-queue tag:** Says "With `--dry-run` after the script name" — fragile until `keeper_cron.sh` accepts `--dry-run` in any position; also note `# upb-keeper-<NAME>` if ever installing a second queue.
6. **Uninstall pipeline:** `(crontab -l 2>/dev/null | grep -v '# upb-keeper-standalone' || true) | crontab -` is correct for single-line and multi-line crontabs on Linux, though suppressing stderr on `crontab -l` would wipe a crontab if `crontab -l` ever failed transiently while `crontab -` succeeded (minor; backing up `crontab -l > /tmp/crontab.bak` first is safer).

---

## 6. Summary Table & Verdicts

| Item | Status | Severity | Evidence | Minimal Fix |
|---|---|---|---|---|
| `keeper_cron.sh` silently drops `--dry-run` after `NAME` and accepts bogus args | **DEFECT** | **high** | `standalone/keeper_cron.sh` `if [[ "${1:-}" == --dry-run ]]` + `NAME=${1:-standalone}` | Parse args in a loop (`--dry-run` anywhere, at most one `NAME` matching `^[A-Za-z0-9._-]+$`, fail closed on unknown/extra args). |
| `keeper_cron.sh` writes fallback log inside git checkout on every healthy tick | **DEFECT** | **medium** | `standalone/keeper_cron.sh`: `$HERE/..` is `<checkout>`, and `. "$HERE/env.sh" >> "$HERE/../keeper_cron.$NAME.log"` creates a 0-byte file every 10 min | Point fallback log outside the checkout (`"$HERE/../../keeper_cron.$NAME.log"` or `"/tmp/upb-keeper_cron.$NAME.log"`), capture `env.sh` error output and write the fallback log **only** on failure; exit non-zero on wrapper failure; use `set -u` with `${DRY[@]+"${DRY[@]}"}`. |
| `keeper_cron.sh` does not redirect `cd "$UPB_REPO"` errors | **DEFECT** | **medium** | `standalone/keeper_cron.sh`: `cd "$UPB_REPO" && "$UPB_PY" ... >> "$RT/keeper_cron.log" 2>&1` | Wrap `{ cd "$UPB_REPO" && "$UPB_PY" ...; } >> "$RT/keeper_cron.log" 2>&1`. |
| Missing `keeper_cron.sh` tests + dead `--proc-locks` assertion + surviving mutations | **MISSING TEST** | **medium** | `tests/test_keeper.py`: 0 tests for `keeper_cron.sh`; `test_relative_paths...` lacks `.worker.lock`; 7 mutations in §4 survive | Add pure subprocess tests for `keeper_cron.sh` (flag order, invalid args, `env.sh` failure, healthy run creates no fallback log inside checkout); add `.worker.lock` to `test_relative_paths...`; add assertions for `healthy` clearing `wait_since`, `--dry-run` on `wait`/`attention`, `seen` union, and `rt`-low `disk_usage`. |
| `docs/STANDALONE.md` omits fallback log, `keeper_start.out`, `KEEPER_ATTENTION` on `idle`, and `env.sh` reminder | **DEFECT** | **low** | `docs/STANDALONE.md` "Keeper" section | Add `. standalone/env.sh` reminder, document fallback log and `keeper_start.out`, clarify `KEEPER_ATTENTION` stays on `start`/`idle` until `healthy` (or manual removal if `idle`), and give full `$UPB_RUNTIME/worker/standalone/...` paths for `mv` commands. |
| `start_worker.sh` uses `tmux set-option` without `-w` | **RISK** | **low** | `standalone/start_worker.sh`: `tmux set-option -t "=upb-$NAME" remain-on-exit off` | Change to `tmux set-option -w -t "=upb-$NAME" remain-on-exit off` (`KEEPER_STOP` in `start_worker.sh` is waived so manual starts still work while paused). |
| `keeper.py` core logic (all 9 invariants, `os.chdir`, `seen` budget, pre-start stop, `heartbeat.json` message, `load_state`, `lock_held`, UTC timestamp) | **CLOSED** | — | `standalone/keeper.py` + 30 passing tests on both ext workers | Remove dead 4th `None` return (`fp`) if convenient (optional cleanup). |

### Verdicts

- **(a) Keep running in `--dry-run`: GO**
  - Safe to keep running overnight: the installed cron line passes `--dry-run` as `$1`, and `keeper.py --dry-run` cannot start a worker or mutate `keeper_state.json` / `KEEPER_ATTENTION`. Remember to delete the stray 0-byte `<checkout>/keeper_cron.standalone.log` once `keeper_cron.sh` is patched.

- **(b) Switch to live after one clean dry-run night: GO WITH CHANGES**
  - `standalone/keeper.py` itself is ready for live use; all Review 2 defects in `keeper.py` are closed. Before removing `--dry-run`, land these exact remaining changes and verify them:
    1. Fix `standalone/keeper_cron.sh`: parse `--dry-run` in any position and validate `NAME`/reject extra args; move the fallback log outside the git checkout and create it only on error (exit non-zero on wrapper error); wrap `{ cd "$UPB_REPO" && ...; } >> "$RT/keeper_cron.log" 2>&1`; use `${DRY[@]+"${DRY[@]}"}` (safe under `set -u`).
    2. Change `tmux set-option` to `tmux set-option -w` in `standalone/start_worker.sh` (waiving `KEEPER_STOP` there).
    3. Add tests for `keeper_cron.sh` and close the surviving mutations in `tests/test_keeper.py` (especially `.worker.lock` in `test_relative_paths...`, `healthy` clearing `wait_since`, `--dry-run` on `wait`/`attention`, `seen` union, and `rt`-low disk check); re-run all tests on both workers.
    4. Update `docs/STANDALONE.md` ("Keeper" section) with the fallback log path, `keeper_start.out`, `. standalone/env.sh` reminder, full paths for `mv` aside, and the note on `KEEPER_ATTENTION` staying during `start`/`idle`.
    5. Run one `env -i` dry-run tick of the **patched** `keeper_cron.sh` on both workers (confirming no file is created in the checkout and a dated line lands in `keeper_cron.log`), and remove any stray `<checkout>/keeper_cron.standalone.log` from tonight's dry-run.

- **(c) What in the dry-run night log would make me refuse the switch to live:**
  1. **Cadence gaps**: fewer than expected 10-minute ticks in `keeper_cron.log` (any gap > 10 min without explanation), undated lines, Python tracebacks, or shell errors.
  2. **Any non-empty fallback log or cron error** (indicates `env.sh` failure, missing `$RT`, or `cd`/`$UPB_PY` failure).
  3. **Any `attention` decision** in `keeper_cron.log` or `keeper_decisions.jsonl` (lock table unreadable, tmux error, `qlive` error, stuck `heartbeat.json`, orphan, queue lock timeout, low disk, or `keeper error`).
  4. **Any `start(dry-run)` while a worker was actually running**, or **`healthy` while no worker was running** (proves `lock_held()` disagrees with actual worker state on that host).
  5. **Two or more consecutive `wait` lines** (>10–20 min): because `--dry-run` does not persist `wait_since`, a stuck tmux session without a worker lock will emit `wait` all night without escalating to `attention`.
  6. **Any `idle` line when an admissible `PENDING` entry was in the queue** (wrong queue path, cwd, or admission mismatch).
  7. **Any unexpected write during `--dry-run`**: `keeper_state.json` or `KEEPER_ATTENTION` created/modified during the dry-run night.

*(Note: this was a read-only code review of the provided bundle; no commands or tests were executed locally and no files were modified.)*
