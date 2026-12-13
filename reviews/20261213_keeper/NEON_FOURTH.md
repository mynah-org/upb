### Verdict: **GO LIVE WITH CONDITIONS**

All conditions below can be met **today** (one small fix + one supervised observation of the natural ~14:53 UTC handoff on both workers) before leaving the keeper unattended tonight.

---

### 1. Review of `standalone/keeper_cron.sh` and wrapper tests (`tests/test_keeper.py:507-555`)

Checked against criteria (a)–(f):

* **Must fix before live — silent failure when `keeper.py` fails to run (criterion c):**
  `standalone/keeper_cron.sh:27-28` does not check the exit status of the `{ cd "$UPB_REPO" && "$UPB_PY" standalone/keeper.py ...; } >> "$RT/keeper_cron.log" 2>&1` block. Because `standalone/keeper.py:30,298` promises exit `0` whenever a decision is taken, any non-zero exit—broken/missing `$UPB_PY` (rc 127), `keeper.py` syntax/import error (e.g. bad `git pull`, rc 1), missing queue file (`standalone/keeper.py:268-270`, rc 2), failed `cd`, or unwritable `keeper_cron.log` (disk full / permissions)—leaves **no** `KEEPER_ATTENTION`, **no** `keeper_decisions.jsonl` entry, **no** `$FALLBACK` log, and empty cron stdout/stderr. Only an undated error (or nothing, on redirect failure) hits `keeper_cron.log`.
  * **Fix (`standalone/keeper_cron.sh:27-28`):** append `|| die "keeper exited $? (see $RT/keeper_cron.log)"` to the `{ ...; } >> "$RT/keeper_cron.log" 2>&1` compound command (in bash, this catches both command non-zero exit and redirect failure).

* **Live-path environment hazard in `standalone/start_worker.sh:9` (criterion e — cron vs tmux):**
  `standalone/start_worker.sh:5` sources `env.sh` in the launcher shell, **not** inside the tmux pane command (`standalone/start_worker.sh:9`).
  * **Warm tmux server:** if *any* tmux server already exists (e.g. an open SSH tmux session that did not source `env.sh`, or a leftover server from the isolated copy), `tmux new-session` does **not** pass `start_worker.sh`'s `env.sh` exports (`HF_HOME`, `UPB_REPO`, `UPB_CPE_ROOT`, `UPB_RUNTIME`, `UPB_FOUNDATION`, `PYTHONDONTWRITEBYTECODE=1`, etc.) to the new pane—it inherits the existing server's global environment.
  * **Cold tmux server (normal unattended case):** `tmux new-session` starts a new server inheriting cron's stripped `PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin` and `SHELL=/bin/sh` (no `~/.bashrc`/`~/.profile`, no `/usr/local/cuda/bin`, no `~/.local/bin`, no venv `bin`), inside cron's PAM/systemd session (where `KillUserProcesses=yes` without linger can reap the newly spawned tmux server immediately after `keeper_cron.sh` exits, *after* `start_worker.sh:11`'s `sleep 2; tmux has-session` already succeeded).
  * **Recommended 1-line hardening (`standalone/start_worker.sh:9`):** prefix the tmux pane command with `. $UPB_REPO/standalone/env.sh && ` so the worker always has the checkout's `env.sh` exports regardless of tmux server state.

* **Minor argument defect (criteria f / a for non-default names):**
  `standalone/keeper_cron.sh:16` allows `.` in `NAME` (`^[A-Za-z0-9][A-Za-z0-9._-]*$`), whereas tmux treats `.` as the window.pane separator in `-t "=upb-$NAME"` (`standalone/keeper.py:81`, `standalone/start_worker.sh:8,10,11`) and rewrites `.` to `_` in session names (`standalone/start_worker.sh:9`). Does not affect `NAME=standalone`, but breaks tmux session detection for any dotted queue name. Fix: `^[A-Za-z0-9][A-Za-z0-9_-]*$`.

* **Minor `env.sh` edge case:**
  `standalone/env.sh:5` (`set -a; . "$UPB_REPO/config/local.env"; set +a`) does not check `.`'s exit status; a syntax error *after* the 9 required variables in `local.env` still returns `0`. Low risk for static `local.env`.

* **Criteria (a), (b), (d) clean in `keeper_cron.sh`:**
  * (a) Wrapper cannot start a second worker; `keeper.lock`, `/proc/locks`, `tmux has-session`, and `start_worker.sh:8` enforce singleton execution (for non-dotted names).
  * (b) Bad arguments, `env.sh` failures, and missing `$RT` exit `1` via `die` without starting anything; `--machine-stop "$UPB_RUNTIME/KEEPER_STOP"` is passed to `keeper.py`, which checks both stop files before deciding (`keeper.py:157`) and immediately before starting (`keeper.py:238`).
  * (d) Writes only to `$RT/keeper_cron.log` or `$FALLBACK` (`${TMPDIR:-/tmp}/...`); `env.sh:9` sets `PYTHONDONTWRITEBYTECODE=1`, so nothing is written inside the checkout.

* **Wrapper test gaps (`tests/test_keeper.py:507-555`):**
  1. `cron()` (`test_keeper.py:517`) replaces `$UPB_PY` with a `fakepy` that always exits `0`, so the tests never catch a non-zero exit from `keeper.py` / missing `$UPB_PY` / missing queue file (the exact bug in `keeper_cron.sh:27-28`), never verify `cd "$UPB_REPO"` (`pwd` is not asserted), and never verify `PYTHONDONTWRITEBYTECODE=1` against real Python.
  2. `queue=None` in `cron()` (`test_keeper.py:508`) is an unused parameter.
  3. `test_keeper.py:548` does not test `""`, `"."`, `".."`, `"a.b"`, or a failing `$UPB_PY`. Add a regression test showing `keeper_cron.sh` writes `$FALLBACK` and exits `1` when `$UPB_PY` exits non-zero (fails on current code, passes after fix).

---

### 2. Dry-run evidence vs going live

**Verdict on evidence:** Sufficient to validate read-only cron health/idle sensing; **not sufficient alone** for unattended live restarts tonight.

* **What the 57-round night proved:** cron cadence (0 gaps on both workers), `keeper_cron.sh` wrapper + `env.sh` under cron, `/proc/locks` `healthy` → lock-released transition on real 8-hour worker expiry, and the post-expiry `idle` path (`tmux`, `qlive`, `heartbeat.json`, `read_queue`, `admissible`).
* **What it did NOT exercise:**
  1. The `start` decision itself (both queues were empty at ~05:07 / 05:10 UTC).
  2. The entire live start path under cron: `act()` → `keeper_state.json` / `keeper_start.out` / `keeper_decisions.jsonl` writes → `start_worker.sh` → `git -C "$UPB_REPO" rev-parse HEAD` (`upb_commit`) → `tmux new-session` → `queue_worker.py` → a real GPU job running under cron's stripped `PATH` and `SHELL=/bin/sh`.
  3. Cold tmux server survival after cron exits (`systemd`/`logind` `KillUserProcesses` / linger), and tmux socket parity between cron and interactive SSH (`session_exists` only ran when no session existed, where exit 1 cannot distinguish "no session" from "wrong socket").
  4. The live checkout (`~/upb`) itself.

* **Minimal supervised check that closes all gaps today (one step at ~14:53 UTC):**
  Ride the natural 8-hour expiry of the 06:53 UTC hand-started workers (~14:53 UTC today, daytime) on **both** workers while watching:
  1. Ensure work is queued past 14:53 UTC and **no other tmux session** is running (so cold tmux server creation from cron is exercised).
  2. Wait for the first cron tick after worker expiry (~14:53–15:05 UTC). Verify `keeper_cron.log` logs `start: next <id>; worker upb-standalone started on ...`, and `keeper_state.json`, `keeper_start.out`, and `keeper_decisions.jsonl` are written.
  3. **≥2 minutes after that cron tick exits:** from SSH, confirm `tmux has-session -t =upb-standalone` succeeds (proves survival past cron exit AND socket parity), `queue_worker.py` holds `worker.lock`, and the admitted GPU job starts and runs cleanly in `keeper.log` / run logs (no missing `PATH`/`CUDA`/`HF_HOME`/env errors).
  4. **Next cron tick (+10 min):** confirm `keeper_cron.log` logs `healthy: a queue worker holds the worker lock`, no `KEEPER_ATTENTION`, no `/tmp/upb-keeper-cron.*.log`, and `git -C ~/upb status --porcelain` is unchanged.

---

### 3. Live checkout (`~/upb`) vs isolated validation copy

**Run live from `~/upb`. Do NOT run live from the isolated validation copy.**

* **Why the isolated copy is wrong for live:** `standalone/env.sh:3` derives `UPB_REPO` from the script's own directory, `standalone/keeper.py:237` calls `HERE/start_worker.sh`, and `standalone/start_worker.sh:9` starts `queue_worker.py` with `cd $UPB_REPO ... --root $UPB_REPO --coord $UPB_REPO --commit $(upb_commit)`. A live keeper running from the isolated copy would silently restart the worker at 14:53 UTC on **frozen code**, a stale `--commit`, and potentially drifted `config/local.env`—and would fail outright if the copy lacks `.git` or is later deleted (deleting `keeper_cron.sh` fails before `die()`, so even `$FALLBACK` stays silent).
* **Safety of `~/upb` with `git pull`:** Hand-started workers already run from `~/upb`. Running the keeper from `~/upb` keeps hand-started and keeper-started workers identical. Safe provided: (1) `keeper_cron.sh:27-28` catches non-zero exit to `$FALLBACK` so a bad pull cannot silently kill the keeper, (2) only tested commits are pulled, and (3) `touch $UPB_RUNTIME/worker/standalone/KEEPER_STOP` is used during any disruptive maintenance pull.

---

### 4. Exact checklist before dropping `--dry-run` (all doable today)

1. **Code fix + test (before live):**
   * Fix `standalone/keeper_cron.sh:27-28` (`|| die "keeper exited $? (see $RT/keeper_cron.log)"`) and drop `.` from `NAME` regex at `standalone/keeper_cron.sh:16`.
   * Recommended alongside it: source `. $UPB_REPO/standalone/env.sh && ` inside the tmux pane command at `standalone/start_worker.sh:9`.
   * Add a regression test in `tests/test_keeper.py` (non-zero `$UPB_PY` exit → `$FALLBACK` written, rc 1) and run `pytest tests/test_keeper.py` **on both Linux workers** in `~/upb` (confirming the 3 `@linux` tests pass, not skipped).
2. **Switch crontab to `~/upb` (both workers):**
   * Pull the fixed commit into `~/upb`, verify `git -C ~/upb status --porcelain` is clean and `~/upb/config/local.env` matches the worker's runtime.
   * Point crontab to `/bin/bash /ABS/PATH/TO/upb/standalone/keeper_cron.sh --dry-run` first for **1 tick** (10 min): confirm `healthy` in `keeper_cron.log`, empty `/tmp/upb-keeper-cron.*.log`, and clean `git status`.
   * Quick check on both hosts: `loginctl show-user "$USER" -p Linger` and `grep KillUserProcesses /etc/systemd/logind.conf` (if `KillUserProcesses=yes`, enable linger before dropping `--dry-run`).
3. **Supervised live handoff (today, ~14:53 UTC, both workers):**
   * Drop `--dry-run` from the crontab line on both workers before the 14:53 UTC expiry, with pending entries queued past 14:53 UTC and no stray tmux sessions.
   * Verify the 4 checks in §2 (`start` logged → tmux & GPU job alive ≥2 min after cron exits and visible from SSH → next tick `healthy` → no `KEEPER_ATTENTION`, no `/tmp` fallback log, clean `~/upb`).
   * Remove/archive the isolated validation copy afterwards so nothing can accidentally point at it.

Once step 3 passes on both workers, the keeper is cleared for unattended operation tonight.
