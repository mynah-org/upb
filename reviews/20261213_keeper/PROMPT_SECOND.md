You are an independent reviewer (role: Neon, high effort). SECOND review of a cron keeper for a GPU queue worker. Your first review ended NO-GO; its summary table and verdict are quoted below. The keeper and its tests were rewritten. Assume the rewrite is wrong until the code shows otherwise, and do not assume your first findings were all correct either: if one was mistaken, say so.

Facts established by execution since the first review (on one of the two Linux machines, in an isolated copy, not the live queue): all 26 tests pass, including the three marked `linux` that use the real kernel lock table and the real queue worker (normal expiry then restart with each entry run once and no REFUSED line; a worker killed with its job alive is not restarted, also after the queue entry is edited back to PENDING). /proc/locks on these machines prints `18: FLOCK  ADVISORY  WRITE <pid> 103:02:<inode> 0 EOF` for a file whose st_dev is major 259 minor 2. The first version blocked on a start command that left a child holding its output pipe; the start output now goes to a file.

Questions:
1. For EACH row of your first summary table: CLOSED / PARTLY / OPEN / WAS NOT A DEFECT, with the code location that decides it and, where open, a concrete scenario.
2. New defects introduced by the rewrite. In particular: lock_held() — the /proc/locks parsing (device formatting for major/minor above 255, overlay or btrfs or bind mounts where st_dev differs from the superblock's device, inode reuse, a WAITING line marked `->`, POSIX locks, namespaces); the heartbeat rule (can a worker that expired NORMALLY leave state RUNNING, or leave a child_pid that later belongs to an unrelated process group, and so latch attention for ever with pending work — read queue_worker.py's beat() calls); the start budget with no time window (a legitimate situation that reaches three starts without a completed run and then never recovers by itself: is that the right trade, and is the reset procedure safe?); the bookkeeping of wait_since and `_dirty`; the order "record the start, re-check the stop file, run the command".
3. Liveness: enumerate every state in which pending admissible work exists, nothing is alive, and the keeper will NOT start — and for each say whether a person is told (KEEPER_ATTENTION + keeper_decisions.jsonl).
4. Safety: enumerate every path from main() to subprocess.run(start) and show that each passed all nine conditions of the docstring in the same round. Is there any exception path that reaches the start?
5. Tests: which of the fourteen surviving mutations of your first review are now killed, which survive, and new ones. Name tests that cannot fail.
6. The cron line below, the disable and the uninstall procedure: accept or correct.
   */10 * * * * . REPO/standalone/env.sh && cd "$UPB_REPO" && "$UPB_PY" standalone/keeper.py --queue "$UPB_RUNTIME/queues/standalone.json" --runtime "$UPB_RUNTIME/worker/standalone" --name standalone --machine-stop "$UPB_RUNTIME/KEEPER_STOP" >> "$UPB_RUNTIME/worker/standalone/keeper_cron.log" 2>&1 # upb-keeper-standalone
   (standalone/env.sh is included below; note that it may `return 2` and that cron's shell is set with SHELL=/bin/bash.)
7. Verdict: GO / GO WITH CHANGES / NO-GO for (a) installing with --dry-run in cron for one night (decisions logged, nothing started), (b) installing live. List the minimal changes for each.

Give a table (item, status, severity, evidence, minimal fix) and the verdict.

===== YOUR FIRST REVIEW: SUMMARY AND VERDICT =====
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


===== FILE standalone/keeper.py =====
#!/usr/bin/env python3
"""Keeper of one standalone queue worker (cron, every 10 minutes; runs on the worker, needs no other machine).

It starts the queue worker when, and only when, ALL of this holds; otherwise it does nothing and says why:
  1. no other keeper is running (non-blocking flock on <runtime>/keeper.lock);
  2. no stop file exists: <runtime>/KEEPER_STOP (this queue) or the machine-wide one (--machine-stop, default
     <runtime>/../../KEEPER_STOP). A manual stop, pause or maintenance state is a file somebody created, and only
     that person removes it. It is looked at again immediately before the start;
  3. nobody holds the worker's singleton locks (<runtime>/worker.lock, <queue>.worker.lock). The locks are READ in
     /proc/locks, never taken: a probe that takes the lock can make a worker that is just starting refuse itself;
  4. no tmux session of the worker exists (a session without the lock is a worker starting or stopping: wait; after
     WAIT_LIMIT_S of that it is reported, not acted on);
  5. no job of the lane is alive without its worker (experiments/r9/qlive.py: job lock, control group, process group
     of the last child) and the worker's last heartbeat does not say RUNNING;
  6. the queue file parses and no entry is RUNNING. An entry left RUNNING by a dead worker is an ORPHAN: this tool
     never decides what happened to it (experiments/r9/qrecover.py and qstale.py do) and never starts beside it;
  7. the queue holds an entry the worker would admit now (queue_worker's own dependency pass and admission, on a
     copy, from the repository's directory as the worker runs; HELD is never admissible; the queue is not written);
  8. the disk has the free space the launchers require (the smaller of the runtime's and the queue's file systems);
  9. the start budget is not used up: at most MAX_STARTS starts while no entry COMPLETED A RUN in between (the
     set of (id, run_id) of entries that ran; a BLOCKED entry, a removed entry or a retry is not progress). There
     is no time window: after the third start without progress the keeper stays in attention until an entry
     completes a run or a person removes keeper_state.json.
The keeper never edits the queue, never kills, never runs an entry and never accounts GPU time: the worker and the
launchers' own guards (gate, budget, disk, dependencies) stay the only path to a job. Any doubt, any error and any
unreadable state = no start, and a record. Decisions other than "healthy" / "idle" are appended to
<runtime>/keeper_decisions.jsonl; "attention" also writes <runtime>/KEEPER_ATTENTION, which only a "healthy" round
removes (a start is not yet a healthy worker).
Disable: touch <runtime>/KEEPER_STOP. Uninstall and cron line: docs/STANDALONE.md, "Keeper".
usage: keeper.py --queue Q.json --runtime DIR --name NAME [--machine-stop FILE] [--start-cmd CMD] [--min-free-gb N] [--dry-run]
exit 0 when a decision was taken (the decision is the output), 2 on a usage error."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "experiments" / "r9"))
import qlive  # noqa: E402
import queue_worker as QW  # noqa: E402

MAX_STARTS = 3
WAIT_LIMIT_S = 1200.0
QUEUE_LOCK_WAIT_S = 10.0
RAN = {"PASS", "FAIL", "INCONCLUSIVE", "FAILED", "SKIPPED", "COMPLETE", "COMPLETE_EXPLORATORY", "COMPLETE_EXPLORATORY_NEGATIVE", "COMPLETE_NEGATIVE"}


def lock_held(path, proc_locks="/proc/locks"):
    """True / False: does any process hold a flock on `path`; None when that cannot be known (the caller refuses).
    Read-only: the lock itself is never requested."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return False                                          # a lock file that does not exist is held by nobody
    except OSError:
        return None
    try:
        lines = open(proc_locks).read().splitlines()
    except OSError:
        return None
    want = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    for line in lines:
        f = line.split()                                      # "1: FLOCK ADVISORY WRITE 1234 103:02:5678 0 EOF" ("->" marks a waiter)
        if "FLOCK" in f and want in f:
            return True
    return False


def session_exists(name):
    try:
        return subprocess.run(["tmux", "has-session", "-t", f"=upb-{name}"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return None                                           # unknown: the caller refuses


def read_queue(path, wait_s=QUEUE_LOCK_WAIT_S):
    """-> (entries, None) or (None, reason). Read under the queue editors' lock (bounded wait), never written."""
    try:
        with open(str(Path(path).resolve()) + ".lock", "a+") as lf:
            end = time.monotonic() + wait_s
            while True:
                try:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except BlockingIOError:
                    if time.monotonic() >= end:
                        return None, f"the queue lock was not free within {wait_s:g} s"
                    time.sleep(0.2)
            entries = QW.entries_of(QW.load_queue(path))
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"queue unreadable: {type(e).__name__}: {e}"
    if not isinstance(entries, list) or any(not isinstance(x, dict) or not isinstance(x.get("id"), str) for x in entries):
        return None, "queue malformed: entries must be objects with a string id"
    if len({x["id"] for x in entries}) != len(entries):
        return None, "queue malformed: duplicate entry ids"
    return entries, None


def admissible(entries):
    """Id of the entry a worker would start now, or None. Works on a copy: neither the list nor the file changes."""
    q = copy.deepcopy(entries)
    QW.apply_reconciliation(q, None)
    entry, _ = QW.admission(q)
    return None if entry is None else entry["id"]


def progress(entries):
    """Fingerprint of the runs that completed: changes only when an entry finishes a run (not on BLOCKED, HELD,
    a removal that leaves the others, or a status edited by hand without a run)."""
    ran = sorted((x["id"], str(x.get("run_id"))) for x in entries if x.get("status") in RAN and x.get("run_id"))
    return hashlib.sha256(json.dumps(ran).encode()).hexdigest()[:16], len(ran)


def load_state(rt):
    """-> (state, None) or (None, reason). A missing file is an empty state; an unreadable or malformed one is NOT."""
    p = Path(rt) / "keeper_state.json"
    try:
        s = json.loads(p.read_text())
    except FileNotFoundError:
        return {"starts": []}, None
    except (OSError, ValueError) as e:
        return None, f"keeper_state.json unreadable ({type(e).__name__}): remove it by hand after looking at the worker"
    ok = isinstance(s, dict) and isinstance(s.get("starts", []), list) and all(
        isinstance(x, list) and len(x) == 3 and isinstance(x[0], (int, float)) and not isinstance(x[0], bool) and isinstance(x[1], str) and isinstance(x[2], int) for x in s.get("starts", []))
    if not ok or not isinstance(s.get("wait_since", 0), (int, float)):
        return None, "keeper_state.json malformed: remove it by hand after looking at the worker"
    s.setdefault("starts", [])
    return s, None


def stop_file(args):
    rt = Path(args.runtime).resolve()
    for stop in (rt / "KEEPER_STOP", Path(args.machine_stop) if args.machine_stop else rt.parent.parent / "KEEPER_STOP"):
        if stop.exists() or stop.is_symlink():                # a broken link is still somebody's stop
            return str(stop)
    return None


def decide(args, now=None, session=session_exists, held=None, free_gb=None, alive=qlive.alive_reasons):
    """-> (decision, detail, state, fingerprint). `start` is the only decision that leads to an action."""
    now = time.time() if now is None else now
    rt = Path(args.runtime).resolve()
    if held is None:
        def held(p):
            return lock_held(p, getattr(args, "proc_locks", None) or "/proc/locks")
    stop = stop_file(args)
    if stop:
        return "stopped", f"stop file {stop}", None, None
    locks = [held(str(Path(args.queue).resolve()) + ".worker.lock"), held(str(rt / "worker.lock"))]
    if any(h is None for h in locks):
        return "attention", "the worker's locks could not be read (/proc/locks)", None, None
    state, err = load_state(rt)
    if any(locks):
        if state is not None and state.get("wait_since"):
            state["wait_since"] = 0; state["_dirty"] = True
        return "healthy", "a queue worker holds the worker lock", state, None
    if err:
        return "attention", err, None, None
    s = session(args.name)
    if s is None:
        return "attention", "tmux could not be asked whether the worker's session exists", state, None
    if s:
        since = state.get("wait_since") or now
        if state.get("wait_since") != since:
            state["wait_since"] = since; state["_dirty"] = True
        if abs(now - since) >= WAIT_LIMIT_S:
            return "attention", f"session upb-{args.name} has existed without the worker lock for {abs(now - since) / 60:.0f} minutes: look at it (nothing was started)", state, None
        return "wait", f"session upb-{args.name} exists without the worker lock (starting or stopping)", state, None
    if state.get("wait_since"):
        state["wait_since"] = 0; state["_dirty"] = True
    try:
        living = alive(str(rt))
    except Exception as e:
        return "attention", f"the lane's jobs could not be checked: {type(e).__name__}: {e}", state, None
    if living:
        return "attention", f"a job of this lane is alive without its worker: {'; '.join(living)[:300]}", state, None
    try:
        hb = json.loads((rt / "heartbeat.json").read_text())
        if not isinstance(hb, dict):
            raise ValueError("not an object")
    except FileNotFoundError:
        hb = {}
    except (OSError, ValueError) as e:
        return "attention", f"heartbeat.json unreadable: {type(e).__name__}", state, None
    if hb.get("state") == "RUNNING":
        return "attention", f"the last heartbeat says a job was RUNNING ({hb.get('entry')}) when the worker went away: resolve it first", state, None
    entries, err = read_queue(args.queue)
    if err:
        return "attention", err, state, None
    orphans = [x["id"] for x in entries if x.get("status") == "RUNNING"]
    if orphans:
        return "attention", f"entries left RUNNING with no worker (orphans; resolve with qrecover.py / qstale.py): {orphans[:5]}", state, None
    try:
        nxt = admissible(entries)
    except Exception as e:                                    # an entry the admission code cannot read: no start
        return "attention", f"admission failed: {type(e).__name__}: {e}", state, None
    if nxt is None:
        return "idle", "no admissible entry", state, None
    if free_gb is None:
        try:
            free_gb = min(shutil.disk_usage(p).free for p in (rt, Path(args.queue).resolve().parent)) / 2**30
        except OSError as e:
            return "attention", f"free space could not be read: {type(e).__name__}", state, None
    if not free_gb >= args.min_free_gb:
        return "attention", f"free space {free_gb:.0f} GiB under the {args.min_free_gb:g} GiB line", state, None
    fp, _ = progress(entries)
    same = [x for x in state["starts"] if x[1] == fp]
    if len(same) >= MAX_STARTS:
        return "attention", f"{len(same)} starts and no entry completed a run since: not started again (remove keeper_state.json to reset, after looking at the worker)", state, fp
    return "start", nxt, state, fp


def record(rt, decision, detail, now):
    with open(Path(rt) / "keeper_decisions.jsonl", "a") as f:
        f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "decision": decision, "detail": detail}, ensure_ascii=False) + "\n")


def act(args, rt, now):
    decision, detail, state, fp = decide(args, now)
    dirty = state.pop("_dirty", False) if state is not None else False
    if dirty and not args.dry_run and decision != "start":
        QW.atomic_write(rt / "keeper_state.json", state)      # since when a session without a worker has been seen
    if decision == "start" and not args.dry_run:
        cmd = shlex.split(args.start_cmd) if args.start_cmd else ["bash", str(HERE / "start_worker.sh"), args.name]
        state["starts"] = state["starts"][-50:] + [[now, fp, len(state["starts"])]]
        QW.atomic_write(rt / "keeper_state.json", state)      # recorded BEFORE the start: a start that hangs or fails still counts
        stop = stop_file(args)                                # a stop created while this round was deciding
        if stop:
            return "stopped", f"stop file {stop} appeared before the start (the attempt is counted)"
        out = rt / "keeper_start.out"                         # a file, not a pipe: a worker that inherits a pipe would hold this round until it ends
        try:
            with open(out, "w") as o:
                r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=o, stderr=subprocess.STDOUT, timeout=120)
            tail = out.read_text(errors="replace").strip()[-200:]
        except (OSError, subprocess.SubprocessError) as e:
            return "attention", f"start command failed: {type(e).__name__}: {e}"
        if r.returncode != 0:
            return "attention", f"start command exit {r.returncode}: {tail}"
        return "start", f"next {detail}; {tail}"
    return decision, detail


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--machine-stop", default=None, help="machine-wide stop file (default <runtime>/../../KEEPER_STOP)")
    ap.add_argument("--start-cmd", default=None, help="default: bash standalone/start_worker.sh NAME")
    ap.add_argument("--min-free-gb", default=os.environ.get("UPB_MIN_FREE_GB", "100"))
    ap.add_argument("--proc-locks", default="/proc/locks", help="the kernel's lock table (tests give a file)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    rt = Path(args.runtime).resolve()
    if not rt.is_dir() or not os.path.isfile(args.queue):
        print(f"keeper: {args.runtime} or {args.queue} does not exist: nothing is created here", file=sys.stderr)
        return 2
    now = time.time()
    try:
        kl = open(rt / "keeper.lock", "a+")
        try:
            fcntl.flock(kl.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0                                          # another keeper is deciding
        args.min_free_gb = float(args.min_free_gb)
        os.chdir(HERE.parent)                                 # the worker's own directory: relative paths in entries mean the same
        decision, detail = act(args, rt, now)
    except Exception as e:                                    # nothing above may end in a start, or in a silent crash
        decision, detail = "attention", f"keeper error: {type(e).__name__}: {e}"
    try:
        if decision not in ("healthy", "idle"):
            record(rt, decision + ("(dry-run)" if args.dry_run else ""), detail, now)
        att = rt / "KEEPER_ATTENTION"
        if not args.dry_run:
            if decision == "attention":
                att.write_text(detail + "\n")
            elif decision == "healthy":
                att.unlink(missing_ok=True)
    except OSError as e:
        print(f"keeper: the decision could not be recorded: {type(e).__name__}: {e}", file=sys.stderr)
    print(f"{decision}: {detail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

===== FILE tests/test_keeper.py =====
"""Keeper of the standalone queue worker (standalone/keeper.py). Pure tests with a temporary queue, a lock table
given as a file and a recorded start command; the cases marked `linux` use the real kernel lock table and the real
queue worker and run on a worker (they are skipped where /proc/locks does not exist). Each case names the failure
it must prevent; the list of mutations it kills is in reviews/20261213_keeper/."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "standalone"))
import keeper as K  # noqa: E402

KEEPER = str(ROOT / "standalone" / "keeper.py")
linux = pytest.mark.skipif(not os.path.exists("/proc/locks"), reason="needs the kernel lock table")


def setup(tmp, entries, wrap=False):
    rt = tmp / "upb-runtime" / "worker" / "standalone"; rt.mkdir(parents=True)
    q = tmp / "upb-runtime" / "queues"; q.mkdir()
    qf = q / "standalone.json"; qf.write_text(json.dumps({"entries": entries} if wrap else entries))
    return SimpleNamespace(queue=str(qf), runtime=str(rt), name="t", min_free_gb=1.0, start_cmd=None, dry_run=False, machine_stop=None, proc_locks=None), rt, qf


def E(i, status="PENDING", **k):
    return {"id": i, "status": status, "command": "true", **k}


def D(a, now=None, session=lambda n: False, held=lambda p: False, free_gb=500, alive=lambda rt: []):
    return K.decide(a, now=now, session=session, held=held, free_gb=free_gb, alive=alive)[:2]


def ran(i, status="PASS"):
    return E(i, status, run_id=f"{i}-run")


# --- the decision ---------------------------------------------------------------------------------------------------
def test_pending_work_and_no_worker_starts_also_in_a_wrapped_queue(tmp_path):
    for wrap in (False, True):
        a, _, _ = setup(tmp_path / str(wrap), [ran("a"), E("b", depends=["a"], allow_dependency_status=["PASS"])], wrap)
        assert D(a) == ("start", "b")


def test_a_healthy_worker_is_not_touched_whichever_lock_it_holds(tmp_path):
    a, rt, qf = setup(tmp_path, [E("a")])
    for which in (str(qf.resolve()) + ".worker.lock", str(rt.resolve() / "worker.lock")):
        assert D(a, held=lambda p, w=which: p == w)[0] == "healthy"
    assert D(a, held=lambda p: None)[0] == "attention"                      # the lock table cannot be read: no start


def test_the_lock_table_is_read_never_taken(tmp_path):
    f = tmp_path / "w.lock"; f.write_text("")
    st = os.stat(f); key = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    table = tmp_path / "locks"
    table.write_text(f"1: POSIX  ADVISORY  WRITE 11 {key} 0 EOF\n2: FLOCK  ADVISORY  WRITE 12 00:01:1 0 EOF\n")
    assert K.lock_held(str(f), str(table)) is False                          # a POSIX lock on it, a flock on another file
    table.write_text(f"1: FLOCK  ADVISORY  WRITE 4242 {key} 0 EOF\n")
    assert K.lock_held(str(f), str(table)) is True
    assert K.lock_held(str(tmp_path / "absent.lock"), str(table)) is False   # no file, no holder; and nothing is created
    assert not (tmp_path / "absent.lock").exists()
    assert K.lock_held(str(f), str(tmp_path / "no_table")) is None
    with open(f, "a+") as h:                                                 # the probe must not need, nor disturb, the lock
        fcntl.flock(h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert K.lock_held(str(f), str(table)) is True


def test_nothing_admissible_means_no_start(tmp_path):
    for n, entries in enumerate(([], [ran("a")], [E("a", "HELD")], [ran("a", "FAILED"), E("b", depends=["a"], allow_dependency_status=["PASS"])],
                                 [E("a", "HELD"), E("b", depends=["a"], allow_dependency_status=["PASS"])])):
        a, _, _ = setup(tmp_path / str(n), entries)
        assert D(a)[0] == "idle", entries


def test_a_dependency_block_that_recovered_is_admissible_as_the_worker_sees_it(tmp_path):
    """The worker runs its dependency pass before admission: an entry blocked by a dependency that now passed returns
    to PENDING. Without the same pass the keeper would call the queue idle for ever."""
    blocked = E("b", "BLOCKED", depends=["a"], allow_dependency_status=["PASS"], blocked_origin="dependency", blocked_kind="DEPENDENCY_RETRYABLE", blocked_by=[{"id": "a"}])
    a, _, qf = setup(tmp_path, [ran("a"), blocked])
    before = json.loads(Path(qf).read_text())
    entries, _ = K.read_queue(a.queue)
    assert K.admissible(entries) == "b" and entries == before               # and the list given was not changed
    assert D(a) == ("start", "b") and json.loads(Path(qf).read_text()) == before


def test_orphans_block_the_start_however_they_show(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a", "RUNNING"), E("b")])
    d = D(a)
    assert d[0] == "attention" and "orphan" in d[1] and "'a'" in d[1]
    a, rt, _ = setup(tmp_path / "2", [E("a"), E("b")])                       # the queue was edited back to PENDING: the job is alive
    d = D(a, alive=lambda r: ["process group 4242 of entry a has living members [4242]"])
    assert d[0] == "attention" and "alive without its worker" in d[1]

    def boom(r):
        raise OSError("no /proc")
    assert D(a, alive=boom)[0] == "attention"
    (rt / "heartbeat.json").write_text(json.dumps({"state": "RUNNING", "entry": "a", "child_pid": None}))
    d = D(a)
    assert d[0] == "attention" and "heartbeat" in d[1]
    (rt / "heartbeat.json").write_text("{broken")
    assert D(a)[0] == "attention"
    (rt / "heartbeat.json").write_text(json.dumps({"state": "IDLE"}))
    assert D(a)[0] == "start"


def test_the_real_liveness_check_sees_a_living_child_recorded_by_the_worker(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        (rt / "heartbeat.json").write_text(json.dumps({"state": "IDLE", "entry": "a", "child_pid": child.pid}))
        d = K.decide(a, session=lambda n: False, held=lambda p: False, free_gb=500)[:2]
        assert d[0] == "attention" and "alive without its worker" in d[1]
    finally:
        child.kill(); child.wait()


def test_manual_stop_files_are_respected_wherever_they_are(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    (rt / "KEEPER_STOP").write_text("maintenance")
    assert D(a)[0] == "stopped"
    (rt / "KEEPER_STOP").unlink(); (tmp_path / "upb-runtime" / "KEEPER_STOP").write_text("x")
    assert D(a)[0] == "stopped"
    (tmp_path / "upb-runtime" / "KEEPER_STOP").unlink()
    a.machine_stop = str(tmp_path / "elsewhere_stop"); assert D(a)[0] == "start"
    os.symlink(str(tmp_path / "nowhere"), a.machine_stop)                    # a broken link is still a stop
    assert D(a)[0] == "stopped"
    os.unlink(a.machine_stop)
    link = tmp_path / "rt_link"; os.symlink(a.runtime, link); a.runtime = str(link)   # the runtime given through a link
    (tmp_path / "upb-runtime" / "KEEPER_STOP").write_text("x"); a.machine_stop = None
    assert D(a)[0] == "stopped"


def test_a_session_without_the_lock_waits_then_asks_for_attention_and_never_starts(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    now = 1_000_000.0
    d, detail, state, _ = K.decide(a, now=now, session=lambda n: True, held=lambda p: False, free_gb=500, alive=lambda r: [])
    assert d == "wait" and state["wait_since"] == now
    (rt / "keeper_state.json").write_text(json.dumps({"starts": [], "wait_since": now}))
    assert D(a, now=now + K.WAIT_LIMIT_S - 1, session=lambda n: True)[0] == "wait"
    assert D(a, now=now + K.WAIT_LIMIT_S, session=lambda n: True)[0] == "attention"
    assert D(a, session=lambda n: None)[0] == "attention"                    # tmux cannot be asked
    d, _, state, _ = K.decide(a, now=now + 5, session=lambda n: False, held=lambda p: False, free_gb=500, alive=lambda r: [])
    assert d == "start" and state["wait_since"] == 0                         # the session went away: the clock is reset


def test_unreadable_or_malformed_queue_fails_closed(tmp_path):
    for n, text in enumerate(("{not json", json.dumps({"x": 1}), json.dumps([{"status": "PENDING"}]), json.dumps([E("a"), E("a")]), json.dumps(["a"]))):
        a, _, qf = setup(tmp_path / str(n), [])
        Path(qf).write_text(text)
        assert D(a)[0] == "attention", text


def test_a_queue_lock_that_is_never_released_is_a_bounded_wait_not_a_hang(tmp_path):
    a, _, qf = setup(tmp_path, [E("a")])
    with open(str(qf.resolve()) + ".lock", "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        t = time.monotonic(); entries, err = K.read_queue(a.queue, wait_s=0.5)
        assert entries is None and "queue lock" in err and time.monotonic() - t < 5
    assert K.read_queue(a.queue, wait_s=0.5)[1] is None


def test_low_or_unknown_disk_is_not_a_start(tmp_path):
    a, _, _ = setup(tmp_path, [E("a")]); a.min_free_gb = 100.0
    assert D(a, free_gb=99.0)[0] == "attention" and D(a, free_gb=float("nan"))[0] == "attention"
    assert D(a, free_gb=100.0)[0] == "start"
    a.min_free_gb = 1e12                                                     # the real reading, against a line no disk meets
    assert K.decide(a, session=lambda n: False, held=lambda p: False, alive=lambda r: [])[0] == "attention"
    a.min_free_gb = 0.0
    assert K.decide(a, session=lambda n: False, held=lambda p: False, alive=lambda r: [])[0] == "start"


def test_the_start_budget_counts_completed_runs_only_and_has_no_window(tmp_path):
    a, rt, qf = setup(tmp_path, [ran("a"), E("b")])
    now = 2_000_000.0
    fp = K.progress(json.loads(Path(qf).read_text()))[0]
    starts = [[now - 90000, fp, 0], [now - 5000, fp, 1], [now + 50, fp, 2]]  # old, recent, and one stamped in the future
    (rt / "keeper_state.json").write_text(json.dumps({"starts": starts}))
    d = D(a, now=now)
    assert d[0] == "attention" and "3 starts" in d[1]
    assert D(a, now=now + 10 * 86400)[0] == "attention"                      # waiting does not reset it
    for not_progress in ([ran("a"), E("b"), E("x", "BLOCKED")], [ran("a"), E("b"), E("x", "HELD")], [ran("a"), E("b"), E("y", "PASS")],   # a status without a run
                         [ran("a"), E("b", "PENDING", run_id="b-old")]):
        Path(qf).write_text(json.dumps(not_progress)); assert D(a, now=now)[0] == "attention", not_progress
    for status in sorted(K.RAN):                                             # any completed run of another entry is progress
        Path(qf).write_text(json.dumps([ran("a"), ran("b", status), E("c")]))
        assert D(a, now=now) == ("start", "c"), status
    Path(qf).write_text(json.dumps([E("b")]))                                # the finished entry was removed: a new fingerprint, but
    (rt / "keeper_state.json").write_text(json.dumps({"starts": [[now, K.progress([E("b")])[0], i] for i in range(3)]}))
    assert D(a, now=now)[0] == "attention"                                   # three starts at THAT fingerprint still stop it
    assert "BLOCKED" not in K.RAN and "HELD" not in K.RAN and "PENDING" not in K.RAN


def test_a_state_file_that_cannot_be_trusted_is_not_an_empty_history(tmp_path):
    for n, text in enumerate(("{broken", json.dumps([]), json.dumps({"starts": ["x"]}), json.dumps({"starts": [["a", "f", 1]]}), json.dumps({"starts": [[1.0, "f"]]}),
                              json.dumps({"starts": [], "wait_since": "x"}), json.dumps({"starts": {}}))):
        a, rt, _ = setup(tmp_path / str(n), [E("a")])
        (rt / "keeper_state.json").write_text(text)
        d = D(a)
        assert d[0] == "attention" and "keeper_state.json" in d[1], text
        assert D(a, held=lambda p: True)[0] == "healthy"                     # a healthy worker stays healthy whatever the file says


# --- the command ----------------------------------------------------------------------------------------------------
def run(a, *extra, start=None, env=None, tmux_rc=1):
    rt = Path(a.runtime); marker = rt / "started.txt"
    fake = rt.parent / "bin"; fake.mkdir(exist_ok=True)                       # a tmux that knows no session (rc 1) unless told otherwise
    (fake / "tmux").write_text(f"#!/bin/sh\necho \"$@\" >> '{rt}/tmux_calls.txt'\nexit {tmux_rc}\n"); (fake / "tmux").chmod(0o755)
    table = rt.parent / "locks_table"
    if not table.exists():
        table.write_text("")
    start = start or f"{sys.executable} -c \"import os,sys; open(r'{marker}','a').write('x' if os.path.exists(r'{rt}/keeper_state.json') else 'EARLY')\""
    cmd = [sys.executable, KEEPER, "--queue", a.queue, "--runtime", a.runtime, "--name", "kt", "--min-free-gb", "0", "--proc-locks", str(table), "--start-cmd", start, *extra]
    e = {**os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}", **(env or {})}
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=e, cwd=str(a.cwd) if getattr(a, "cwd", None) else None), marker


def decisions(rt):
    p = Path(rt) / "keeper_decisions.jsonl"
    return [json.loads(x)["decision"] for x in p.read_text().splitlines()] if p.exists() else []


def test_a_start_is_recorded_before_it_runs_counted_and_stops_at_three(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    for n in (1, 2, 3):
        r, marker = run(a)
        assert r.returncode == 0 and r.stdout.startswith("start:"), r.stdout + r.stderr
        assert marker.read_text() == "x" * n                                 # the state file existed when the start command ran
        assert len(json.loads((rt / "keeper_state.json").read_text())["starts"]) == n
    assert "has-session -t =upb-kt" in (rt / "tmux_calls.txt").read_text()   # the exact-match form: no prefix collision
    r, marker = run(a)
    assert r.stdout.startswith("attention:") and marker.read_text() == "xxx" and (rt / "KEEPER_ATTENTION").exists()
    assert decisions(rt) == ["start"] * 3 + ["attention"]
    r, _ = run(a)                                                            # and it stays there: a later round does not clear the flag
    assert r.stdout.startswith("attention:") and (rt / "KEEPER_ATTENTION").exists()


def test_a_start_command_that_fails_is_attention_is_counted_and_does_not_clear_the_flag(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    (rt / "KEEPER_ATTENTION").write_text("earlier\n")
    for start in ("false", "/no/such/command", "'unbalanced"):
        r, _ = run(a, start=start)
        assert r.returncode == 0 and r.stdout.startswith("attention:"), (start, r.stdout, r.stderr)
        assert (rt / "KEEPER_ATTENTION").exists() and "Traceback" not in r.stderr
    assert len(json.loads((rt / "keeper_state.json").read_text())["starts"]) >= 2   # failed starts use the budget


def test_attention_is_cleared_only_by_a_healthy_round(tmp_path):
    a, rt, qf = setup(tmp_path, [E("a")])
    (rt / "KEEPER_ATTENTION").write_text("earlier\n")
    r, _ = run(a)
    assert r.stdout.startswith("start:") and (rt / "KEEPER_ATTENTION").exists()          # a start is not yet a healthy worker
    lock = Path(str(qf.resolve()) + ".worker.lock"); lock.write_text("")
    st = os.stat(lock)
    (rt.parent / "locks_table").write_text(f"1: FLOCK  ADVISORY  WRITE 77 {os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino} 0 EOF\n")
    n = len(decisions(rt))
    r, _ = run(a, "--dry-run")
    assert r.stdout.startswith("healthy:") and (rt / "KEEPER_ATTENTION").exists()        # a dry run changes nothing
    r, _ = run(a)
    assert r.stdout.startswith("healthy:") and not (rt / "KEEPER_ATTENTION").exists()
    assert len(decisions(rt)) == n                                                       # healthy rounds are not logged


def test_idle_rounds_are_not_logged_and_dry_run_starts_nothing(tmp_path):
    a, rt, _ = setup(tmp_path, [ran("a")])
    r, marker = run(a)
    assert r.stdout.startswith("idle:") and decisions(rt) == [] and not marker.exists()
    a, rt, _ = setup(tmp_path / "2", [E("a")])
    r, marker = run(a, "--dry-run")
    assert r.stdout.startswith("start:") and not marker.exists() and not (rt / "keeper_state.json").exists() and decisions(rt) == ["start(dry-run)"]


def test_stop_files_stop_the_command_too(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    (rt / "KEEPER_STOP").write_text("x")
    r, marker = run(a)
    assert r.stdout.startswith("stopped:") and not marker.exists()
    (rt / "KEEPER_STOP").unlink(); stop = tmp_path / "machine_stop"; stop.write_text("x")
    r, marker = run(a, "--machine-stop", str(stop))
    assert r.stdout.startswith("stopped:") and not marker.exists()
    stop.unlink()                                                            # a stop that appears while the round is deciding
    r, marker = run(a, start="true", env={})                                 # (baseline: starts)
    assert r.stdout.startswith("start:")


def test_concurrent_keepers_only_one_decides(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    with open(rt / "keeper.lock", "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        r, marker = run(a)
        assert r.returncode == 0 and r.stdout == "" and not marker.exists()
    slow = f"{sys.executable} -c \"import time; time.sleep(1.5); open(r'{rt}/started.txt','a').write('x')\""
    procs = [subprocess.Popen([sys.executable, KEEPER, "--queue", a.queue, "--runtime", a.runtime, "--name", "kt", "--min-free-gb", "0", "--proc-locks", str(rt.parent / "locks_table"), "--start-cmd", slow],
                              stdout=subprocess.PIPE, text=True, env={**os.environ, "PATH": f"{rt.parent / 'bin'}{os.pathsep}{os.environ['PATH']}"}) for _ in range(5)]
    outs = [p.communicate(timeout=60)[0] for p in procs]
    assert sum(o.startswith("start:") for o in outs) == 1 and (rt / "started.txt").read_text() == "x", outs


def test_errors_are_a_recorded_attention_never_a_crash_or_a_start(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    r, marker = run(a, "--min-free-gb", "not-a-number")
    assert r.returncode == 0 and r.stdout.startswith("attention: keeper error") and not marker.exists() and "Traceback" not in r.stderr
    Path(a.queue + ".worker.lock").write_text("")                           # a lock file exists and the lock table cannot be read
    r, marker = run(a, "--proc-locks", str(tmp_path / "no_table"))
    assert r.stdout.startswith("attention:") and not marker.exists()
    assert decisions(rt) == ["attention", "attention"] and (rt / "KEEPER_ATTENTION").exists()


def test_missing_runtime_or_queue_creates_nothing(tmp_path):
    a, rt, qf = setup(tmp_path, [E("a")])
    for q, r_ in ((str(tmp_path / "q.json"), str(rt)), (str(qf), str(tmp_path / "rt"))):
        r = subprocess.run([sys.executable, KEEPER, "--queue", q, "--runtime", r_, "--name", "x"], capture_output=True, text=True)
        assert r.returncode == 2
    assert not (tmp_path / "rt").exists() and not (rt / "keeper.lock").exists()


def test_the_keeper_decides_from_the_repository_directory_whatever_cron_gives_it(tmp_path):
    """An entry that requires a result of another queue named by a relative path: read from the wrong directory it
    looks like 'wait' and the queue idle. The keeper changes to the repository's directory, as the worker does."""
    rel = Path("tests") / f".keeper_other_queue_{os.getpid()}.json"
    other = ROOT / rel
    other.write_text(json.dumps([{"id": "p", "status": "PASS", "artifact_state": "READY", "run_id": "p-1"}]))
    try:
        a, rt, _ = setup(tmp_path, [E("a", requires=[{"id": "p", "queue": str(rel), "artifact_state": "READY"}])])
        a.cwd = tmp_path
        r, marker = run(a)
        assert r.stdout.startswith("start:"), r.stdout + r.stderr
    finally:
        other.unlink()


# --- with the real kernel lock table and the real worker (run on a worker) -------------------------------------------
def worker_cmd(a, max_s):
    return (f"bash -c \"cd '{ROOT}' && nohup '{sys.executable}' standalone/queue_worker.py --queue '{a.queue}' --runtime '{a.runtime}' --root '{ROOT}' --coord '{ROOT}' "
            f"--worker kt --commit test --poll-s 0.5 --max-runtime-s {max_s} >> '{a.runtime}/worker.out' 2>&1 &\"")


def real(a, start):
    return subprocess.run([sys.executable, KEEPER, "--queue", a.queue, "--runtime", a.runtime, "--name", f"keeper-test-{os.getpid()}", "--min-free-gb", "0", "--start-cmd", start],
                          capture_output=True, text=True, timeout=120).stdout


def status(a):
    return {x["id"]: x.get("status") for x in json.loads(Path(a.queue).read_text())}


def wait_for(cond, s=60):
    end = time.monotonic() + s
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.3)
    return False


@linux
def test_linux_a_held_flock_is_seen_in_the_kernel_table_and_a_released_one_is_not(tmp_path):
    f = tmp_path / "w.lock"
    with open(f, "a+") as h:
        assert K.lock_held(str(f)) is False
        fcntl.flock(h.fileno(), fcntl.LOCK_EX)
        assert K.lock_held(str(f)) is True
    assert K.lock_held(str(f)) is False


@linux
def test_linux_normal_expiry_then_restart_runs_each_entry_once(tmp_path):
    a, rt, qf = setup(tmp_path, [E("e1", command="sleep 3"), E("e2", command="sleep 1", depends=["e1"], allow_dependency_status=["PASS", "COMPLETE", "INCONCLUSIVE", "FAIL"])])
    assert real(a, worker_cmd(a, 1)).startswith("start:")                   # this worker's runtime ends during e1
    assert wait_for(lambda: K.lock_held(str(qf.resolve()) + ".worker.lock") is True, 20)
    assert real(a, worker_cmd(a, 1)).startswith("healthy:")                 # and it is left alone while it lives
    assert wait_for(lambda: K.lock_held(str(qf.resolve()) + ".worker.lock") is False and status(a)["e1"] not in ("PENDING", "RUNNING"))
    assert status(a)["e2"] == "PENDING"
    assert real(a, worker_cmd(a, 30)).startswith("start:")                  # normal expiry with pending work: restarted
    assert wait_for(lambda: status(a)["e2"] not in ("PENDING", "RUNNING"))
    t = time.monotonic(); assert real(a, "bash -c 'sleep 20 &'").startswith(("healthy:", "idle:", "start:")) and time.monotonic() - t < 10   # a start command that leaves a child does not hold the keeper
    runs = sorted(p.name.rsplit("-", 1)[0] for p in (rt / "runs").iterdir())
    assert runs == ["e1", "e2"], runs                                        # each entry ran exactly once
    assert "REFUSED" not in (rt / "worker.out").read_text()
    wait_for(lambda: K.lock_held(str(qf.resolve()) + ".worker.lock") is False, 45)


@linux
def test_linux_a_killed_worker_with_a_living_job_is_never_restarted_beside_it(tmp_path):
    a, rt, qf = setup(tmp_path, [E("e1", command="sleep 40"), E("e2")])
    assert real(a, worker_cmd(a, 600)).startswith("start:")
    assert wait_for(lambda: status(a)["e1"] == "RUNNING" and (rt / "heartbeat.json").exists() and json.loads((rt / "heartbeat.json").read_text()).get("child_pid"), 30)
    hb = json.loads((rt / "heartbeat.json").read_text())
    os.kill(hb["worker_pid"], 9)
    try:
        assert wait_for(lambda: K.lock_held(str(qf.resolve()) + ".worker.lock") is False, 20)
        out = real(a, worker_cmd(a, 600))
        assert out.startswith("attention:"), out                             # the entry is RUNNING and its job lives
        q = json.loads(Path(qf).read_text()); q[0]["status"] = "PENDING"; Path(qf).write_text(json.dumps(q))
        out = real(a, worker_cmd(a, 600))
        assert out.startswith("attention:") and status(a) == {"e1": "PENDING", "e2": "PENDING"}, out   # edited queue: still refused
        assert (rt / "KEEPER_ATTENTION").exists() and len(list((rt / "runs").iterdir())) == 1
    finally:
        try:
            os.killpg(hb["child_pid"], 9)
        except OSError:
            pass

===== FILE standalone/start_worker.sh =====
#!/usr/bin/env bash
# One queue worker for standalone entries, in tmux, started from this checkout (standalone/queue_worker.py: the
# worker the campaign lanes run, byte for byte). usage: start_worker.sh [QUEUE_NAME=standalone]
set -euo pipefail
. "$(dirname "$0")/env.sh"
NAME=${1:-standalone}; Q="$UPB_RUNTIME/queues/$NAME.json"; RT="$UPB_RUNTIME/worker/$NAME"
mkdir -p "$UPB_RUNTIME/queues" "$RT/runs"; [[ -s "$Q" ]] || echo "[]" > "$Q"
if tmux has-session -t "=upb-$NAME" 2>/dev/null; then echo "session upb-$NAME exists"; exit 0; fi
tmux new-session -d -s "upb-$NAME" "cd $UPB_REPO && $UPB_PY standalone/queue_worker.py --queue $Q --runtime $RT --root $UPB_REPO --coord $UPB_REPO --worker $NAME --commit $(upb_commit) --python $UPB_PY --max-runtime-s 28800 2>&1 | tee -a $RT/keeper.log"
sleep 2; tmux has-session -t "=upb-$NAME" && echo "worker upb-$NAME started on $Q"

===== FILE standalone/env.sh =====
# Source this file: it loads config/local.env and exports what the standalone launchers need. No default points
# into another project's workspace; a missing variable is an error, not a fallback.
UPB_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ! -f "$UPB_REPO/config/local.env" ]]; then echo "config/local.env is missing: copy config/standalone.env.example and edit it" >&2; return 2 2>/dev/null || exit 2; fi
set -a; . "$UPB_REPO/config/local.env"; set +a
for v in UPB_PY UPB_RUNTIME UPB_FOUNDATION UPB_HF_HOME UPB_POCKET_ROOT UPB_PHONEME_ROOT UPB_STAGE UPB_STIT_HISTORICAL UPB_MIN_FREE_GB; do
  if [[ -z "${!v:-}" ]]; then echo "config/local.env does not set $v" >&2; return 2 2>/dev/null || exit 2; fi
done
export UPB_REPO UPB_CPE_ROOT="$UPB_REPO/runtime/cpe" HF_HOME="$UPB_HF_HOME" PYTHONDONTWRITEBYTECODE=1
upb_need_free() { local free; free=$(df --output=avail -BG "$UPB_RUNTIME" | tail -1 | tr -dc 0-9)
  if (( free < UPB_MIN_FREE_GB + ${1:-0} )); then echo "free space ${free} GB is under the ${UPB_MIN_FREE_GB} GB line plus ${1:-0} GB needed" >&2; return 5; fi; }
upb_commit() { git -C "$UPB_REPO" rev-parse HEAD; }
upb_clean() { [[ -z "$(git -C "$UPB_REPO" status --porcelain --untracked-files=no)" ]]; }

===== FILE standalone/queue_worker.py =====
#!/usr/bin/env python3
"""Persistent dependency-aware UPB experiment worker.

This worker is intentionally self-contained so it can survive the coordinator
session. Each DGX owns one queue and runtime registry; all commands are trusted
research commands from the canonical branch. It never mutates model parents or
release branches.

Safeguards v1 (2026-12-05, overnight FAILURE_AUDIT F01 F02 F03 F09 F12 F18):
- every queue read-modify-write holds an exclusive flock on <queue>.lock (the queue editors take the same lock);
- singleton: one worker per runtime dir and per queue file (non-blocking flock on <runtime>/worker.lock and
  <queue>.worker.lock); a second worker exits with rc 3 before touching the queue;
- the heartbeat file is refreshed while a job runs (every 30 s);
- optional entry fields (all backward compatible; legacy entries run as before):
    "source_identity": manifest path checked by check_source_identity.py before any other preflight;
                 a non-zero result blocks the main command (the manifest checks actual imports and hashes);
    "preflight": command run before the main command; rc != 0 or timeout -> status BLOCKED, taxonomy BLOCKED,
                 main command never started (preflight_timeout_s, default 1800);
    "expect":    EXPECT spec (path, interpolated like other fields, or an inline object) checked by
                 verify_artifacts.py on the run dir after the command; only a verified run can map to PASS; a
                 mismatch -> status INCONCLUSIVE, taxonomy TECHNICAL_FAILURE, artifact_state INCOMPLETE;
    "requires":  [{"id": X, "artifact_state": "READY" | [..], "queue": other_queue.json?, "run_id"?, "result_sha256"?}]
                 admission on the producer's RECORDED artifact_state; a missing producer, or a terminal producer whose
                 state is not allowed, makes the consumer BLOCKED (never runnable). A non-READY state (legacy UNKNOWN,
                 UNVERIFIED) is accepted only when the requirement pins the producer's run_id.
- every run record and queue entry carries raw_status (the child's own status), taxonomy (TECHNICAL_FAILURE /
  BLOCKED / INCONCLUSIVE / FAIL / PASS) and artifact_state (READY / INCOMPLETE / UNVERIFIED / NONE). Non-zero rc,
  timeout or a resource-limit kill is TECHNICAL_FAILURE and never PASS, even if the child exits 0 after TERM.
  The legacy status strings (PASS / FAIL / INCONCLUSIVE / FAILED) and allow-lists are unchanged; BLOCKED is new.
- a dependency (depends or requires) on an ID absent from the queue makes the entry BLOCKED instead of a silent hang.
- entries dispatched without "expect" get dispatch_warning (their artifact_state stays UNVERIFIED).

Safeguards v2 (2026-12-10, R3 implementation audit D-05 and second review): dependency outcomes are propagated.
Before v2 an entry whose `depends` item ended in a status outside its allow-list stayed PENDING for ever (invisible
dead entry; it stalled a serial gate). `reconcile_dependencies` runs under the queue lock before every admission:
- a PENDING entry with a dependency in a FINAL status it does not accept becomes BLOCKED, with `blocked_origin:
  "dependency"`, `blocked_by` (the dependency ids and the run each one ended with) and `blocked_kind`:
    DEPENDENCY_RETRYABLE   every blocking dependency failed technically (taxonomy TECHNICAL_FAILURE: crash, timeout,
                           kill, missing result): a bounded retry of the dependency may clear it;
    DEPENDENCY_DEFINITIVE  at least one blocking dependency ended with a verdict (FAIL, INCONCLUSIVE, a failed
                           preflight or gate, a block that is not itself a dependency block, or a non-zero exit
                           whose own result file reports one of the entry's fail_statuses: a check that judged
                           and said no is a verdict, not a crash);
    DEPENDENCY_TRANSITIVE  blocked only through entries that are themselves dependency-blocked;
  the block is propagated to the entries that depend on it in the same pass (fixed point).
- re-evaluation: an entry blocked by this mechanism (and only by it) returns to PENDING as soon as none of its
  dependencies is in a final non-accepted status any more, i.e. after an authorised retry or correction of the
  dependency (qretry); the previous block is appended to `block_history`. Nothing else un-blocks an entry.
- HELD is a decision and is never changed here, whatever its dependencies did; RUNNING and final entries are
  never changed; a dependency that is PENDING, RUNNING or HELD makes the dependent wait, not block.
- the pass is a pure function of the queue: repeating it, or running it after a reboot, changes nothing more.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


SAFEGUARDS = "upb-queue-safeguards/2 (2026-12-10)"
TERMINAL = {"PASS", "FAIL", "INCONCLUSIVE", "FAILED", "SKIPPED", "COMPLETE_HISTORY", "BLOCKED"}
TAXONOMY = ("TECHNICAL_FAILURE", "BLOCKED", "INCONCLUSIVE", "FAIL", "PASS")
WAITING = {"PENDING", "RUNNING", "HELD"}
DEFAULT_ALLOW = ["PASS", "FAIL", "INCONCLUSIVE", "COMPLETE", "COMPLETE_EXPLORATORY", "COMPLETE_EXPLORATORY_NEGATIVE", "COMPLETE_NEGATIVE", "COMPLETE_HISTORY"]
VERIFY = os.environ.get("UPB_VERIFY_ARTIFACTS", str(Path.home() / "fable-upb-staging/jobs/verify_artifacts.py"))
HEARTBEAT_S = float(os.environ.get("UPB_HEARTBEAT_S", "30"))     # heartbeat refresh while a job runs
TERM_GRACE_S = float(os.environ.get("UPB_TERM_GRACE_S", "15"))   # TERM -> KILL grace on timeout / resource limit


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def entries_of(container):
    """A queue file is a list of entries or a dict with "entries"."""
    return container["entries"] if isinstance(container, dict) else container


def load_queue(path):
    with open(path) as f:
        return json.load(f)


def save_queue(path, queue):
    atomic_write(path, queue)


class QueueLock:
    """Exclusive flock on <queue>.lock around a queue read-modify-write (shared convention with the queue editors)."""
    def __init__(self, queue_path):
        self.path = str(Path(queue_path).resolve()) + ".lock"

    def __enter__(self):
        self.f = open(self.path, "a+")
        fcntl.flock(self.f.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.f.fileno(), fcntl.LOCK_UN)
        self.f.close()


def acquire_singleton(paths):
    """Non-blocking flock on each path; refuse (rc 3) if another worker holds one. The handles must stay open."""
    held = []
    for p in paths:
        f = open(p, "a+")
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            try:
                holder = Path(p).read_text().strip()
            except Exception:
                holder = "?"
            print(f"{now()} REFUSED: another queue worker holds {p} ({holder}); this worker exits without touching the queue", file=sys.stderr, flush=True)
            sys.exit(3)
        f.seek(0); f.truncate(); f.write(f"pid {os.getpid()} host {socket.gethostname()} since {now()}\n"); f.flush()
        held.append(f)
    return held


def append_jsonl(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush(); os.fsync(f.fileno())
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def interpolate(value, ctx):
    if isinstance(value, str):
        return value.format(**ctx)
    if isinstance(value, dict):
        return {k: interpolate(v, ctx) for k, v in value.items()}
    if isinstance(value, list):
        return [interpolate(v, ctx) for v in value]
    return value


def result_status(entry, result, returncode):
    """Legacy status mapping (unchanged)."""
    if returncode != 0:
        return "FAILED"
    if not isinstance(result, dict):
        return "INCONCLUSIVE"
    raw = str(result.get("promotion_status", result.get("status", ""))).upper()
    if raw in {str(x).upper() for x in entry.get("pass_statuses", [])}:
        return "PASS"
    if raw in {str(x).upper() for x in entry.get("fail_statuses", [])}:
        return "FAIL"
    return "INCONCLUSIVE"


def raw_status_of(result):
    if result is None:
        return "NO_RESULT"
    if not isinstance(result, dict):
        return "INVALID_RESULT"
    return str(result.get("promotion_status", result.get("status", "")) or "NO_STATUS").upper()


def classify(entry, result, returncode, killed, stale, verified):
    """-> (status, taxonomy). killed: None / TIMEOUT / RESOURCE_LIMIT; verified: None (no expect) / True / False."""
    raw = raw_status_of(result)
    child_tax = result.get("taxonomy") if isinstance(result, dict) and result.get("taxonomy") in TAXONOMY else None
    if killed:
        return "FAILED", "TECHNICAL_FAILURE"
    if returncode != 0:
        return "FAILED", "TECHNICAL_FAILURE"
    if stale:
        return "INCONCLUSIVE", "TECHNICAL_FAILURE"
    if verified is False:
        return "INCONCLUSIVE", "TECHNICAL_FAILURE"
    status = result_status(entry, result, returncode)
    if status == "PASS":
        if child_tax in ("TECHNICAL_FAILURE", "BLOCKED"):
            return "INCONCLUSIVE", child_tax
        return "PASS", child_tax if child_tax in ("FAIL", "INCONCLUSIVE") else "PASS"
    if status == "FAIL":
        return "FAIL", child_tax if child_tax in ("TECHNICAL_FAILURE", "BLOCKED", "INCONCLUSIVE") else "FAIL"
    if raw in ("NO_RESULT", "INVALID_RESULT", "NO_STATUS"):
        return "INCONCLUSIVE", "TECHNICAL_FAILURE"
    if child_tax and child_tax != "PASS":
        return "INCONCLUSIVE", child_tax
    if raw in ("PREFLIGHT_FAILED", "SKIPPED", "BLOCKED"):
        return "INCONCLUSIVE", "BLOCKED"
    if raw in ("FAILED", "ERROR", "TECHNICAL_FAILURE", "TIMEOUT", "INCOMPLETE"):
        return "INCONCLUSIVE", "TECHNICAL_FAILURE"
    return "INCONCLUSIVE", "INCONCLUSIVE"


def read_result(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        return {"status": "INVALID_RESULT", "error": f"{type(exc).__name__}: {exc}"}


def gpu_snapshot():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], text=True, stderr=subprocess.STDOUT, timeout=5)
        return out.strip().splitlines()
    except Exception as exc:
        return [f"unavailable:{type(exc).__name__}:{exc}"]


def terminate_group(proc, grace=TERM_GRACE_S):
    """TERM the process group, wait up to grace s for the leader, then KILL whatever is left of the group."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run_command(command, cwd, env, output, timeout_s, beat, limit_mb=None):
    """Run one shell command in its own session. -> (returncode, killed) with killed None / TIMEOUT / RESOURCE_LIMIT."""
    proc = subprocess.Popen(["bash", "-lc", command], cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + float(timeout_s)
    killed, last_beat = None, 0.0
    while proc.poll() is None:
        if time.monotonic() >= deadline:
            killed = "TIMEOUT"
            break
        if limit_mb:
            nums = []
            for line in gpu_snapshot():
                try: nums.append(int(line.split(",")[1].strip().split()[0]))
                except Exception: pass
            if nums and max(nums) > int(limit_mb):
                output.write(f"\nRESOURCE_LIMIT gpu_memory_mb={max(nums)} limit={limit_mb}\n"); output.flush()
                killed = "RESOURCE_LIMIT"
                break
        if time.monotonic() - last_beat >= HEARTBEAT_S:
            beat("RUNNING", proc.pid); last_beat = time.monotonic()
        time.sleep(2)
    if killed:
        terminate_group(proc)
        output.write(f"\n{killed}: process group terminated (TERM, {TERM_GRACE_S} s grace, KILL); rc={proc.returncode}\n"); output.flush()
    return proc.returncode, killed


def run_entry(entry, args, beat):
    run_id = f"{entry['id']}-{dt.datetime.now().strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = args.runtime / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = {"root": str(args.root), "evac": str(args.root.parent), "coord": str(args.coord), "runtime": str(args.runtime), "run_dir": str(run_dir), "python": args.python, "pocket": str(args.root.parent / "upb-pocket-tts"), "training": str(args.root.parent / "runtime" / "training"), "metadata": str(args.root / "datasets/doreco_beja_quantity/metadata_fullphones.jsonl"), "host": socket.gethostname()}
    command = interpolate(entry["command"], ctx)
    env = os.environ.copy()
    env.update({k: interpolate(v, ctx) for k, v in entry.get("env", {}).items()})
    env.update({"UPB_QUEUE_EXPERIMENT": entry["id"], "UPB_RUN_DIR": str(run_dir), "UPB_CANONICAL_COMMIT": args.commit})
    log = run_dir / "process.log"
    provenance = {"id": entry["id"], "worker": args.worker, "run_id": run_id, "started_at": now(), "host": socket.gethostname(), "canonical_commit": args.commit, "command": command, "env_keys": sorted(entry.get("env", {})), "timeout_s": entry.get("timeout_s", 1800), "gpu_before": gpu_snapshot(), "safeguards": SAFEGUARDS, "worker_pid": os.getpid()}
    atomic_write(run_dir / "provenance.json", provenance)
    t_start = time.time()
    returncode, killed, source_identity_rc, preflight_rc, verified, verify_report = None, None, None, None, None, None
    with open(log, "w") as output:
        output.write(json.dumps(provenance, indent=2) + "\n\n")
        output.flush()
        if entry.get("source_identity"):
            manifest = interpolate(entry["source_identity"], ctx)
            helper = args.coord / "scripts" / "check_source_identity.py"
            source_identity_cmd = (
                f"{shlex.quote(args.python)} {shlex.quote(str(helper))} "
                f"--manifest {shlex.quote(str(manifest))} --json"
            )
            provenance.update({"source_identity_manifest": str(manifest), "source_identity_command": source_identity_cmd})
            with open(run_dir / "preflight.log", "w") as plog:
                plog.write(f"$ {source_identity_cmd}\n\n"); plog.flush()
                source_identity_rc, skilled = run_command(source_identity_cmd, str(args.coord), env, plog, entry.get("source_identity_timeout_s", 120), beat)
            output.write(f"SOURCE_IDENTITY rc={source_identity_rc} killed={skilled} (preflight.log)\n"); output.flush()
            if source_identity_rc != 0 or skilled:
                provenance.update({"finished_at": now(), "returncode": None, "timed_out": False, "killed": None,
                                   "source_identity_rc": source_identity_rc, "preflight_rc": None, "status": "BLOCKED",
                                   "taxonomy": "BLOCKED", "raw_status": "SOURCE_IDENTITY_FAILED", "artifact_state": "NONE",
                                   "result_file": None, "result_sha256": None, "gpu_after": gpu_snapshot(),
                                   "note": "source identity failed: main command never started"})
                atomic_write(run_dir / "provenance.json", provenance)
                output.write("SOURCE_IDENTITY_FAILED: main command not started\n"); output.flush()
                return "BLOCKED", run_id, None, provenance
        if entry.get("preflight"):
            pre = interpolate(entry["preflight"], ctx)
            provenance["preflight"] = pre
            with open(run_dir / "preflight.log", "a" if source_identity_rc is not None else "w") as plog:
                if source_identity_rc is not None:
                    plog.write("\n")
                plog.write(f"$ {pre}\n\n"); plog.flush()
                preflight_rc, pkilled = run_command(pre, str(args.coord), env, plog, entry.get("preflight_timeout_s", 1800), beat)
            output.write(f"PREFLIGHT rc={preflight_rc} killed={pkilled} (preflight.log)\n"); output.flush()
            if preflight_rc != 0 or pkilled:
                provenance.update({"finished_at": now(), "returncode": None, "timed_out": False, "killed": None, "preflight_rc": preflight_rc, "status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "PREFLIGHT_FAILED", "artifact_state": "NONE", "result_file": None, "result_sha256": None, "gpu_after": gpu_snapshot(), "note": "preflight failed: main command not started"})
                atomic_write(run_dir / "provenance.json", provenance)
                return "BLOCKED", run_id, None, provenance
        output.write("$ " + command + "\n\n"); output.flush()
        returncode, killed = run_command(command, str(args.coord), env, output, entry.get("timeout_s", 1800), beat, entry.get("max_gpu_memory_mb"))
    result_path = Path(interpolate(entry.get("result_file", "{run_dir}/results.json"), ctx))
    result = read_result(result_path)
    stale = result_path.exists() and result_path.stat().st_mtime < t_start - 1
    if entry.get("expect"):
        spec = entry["expect"]
        if isinstance(spec, dict):
            spec_path = run_dir / "expect.json"; atomic_write(spec_path, interpolate(spec, ctx))
        else:
            spec_path = Path(interpolate(spec, ctx))
        verify_report = run_dir / "verify_artifacts.json"
        with open(run_dir / "verify.log", "w") as vlog:
            vcmd = " ".join(shlex.quote(str(x)) for x in (sys.executable, VERIFY, run_dir, spec_path, "--out", verify_report))
            vlog.write(f"$ {vcmd}\n\n"); vlog.flush()
            vrc, vkilled = run_command(vcmd, str(args.coord), env, vlog, entry.get("expect_timeout_s", 1800), beat)
        verified = (vrc == 0 and not vkilled)
    status, taxonomy = classify(entry, result, returncode, killed, stale, verified)
    if verified is None:
        artifact_state = "UNVERIFIED"
    elif not verified:
        artifact_state = "INCOMPLETE"
    else:
        artifact_state = "READY" if (returncode == 0 and not killed and not stale) else "UNVERIFIED"
    verdict = result.get("verdict", result.get("decision")) if isinstance(result, dict) else None
    provenance.update({"finished_at": now(), "returncode": returncode, "timed_out": killed == "TIMEOUT", "killed": killed,
                       "source_identity_rc": source_identity_rc, "preflight_rc": preflight_rc,
                       "status": status, "taxonomy": taxonomy, "raw_status": "STALE_RESULT" if stale else raw_status_of(result), "artifact_state": artifact_state,
                       "verified": verified, "verify_report": str(verify_report) if verify_report else None, "verdict": verdict if isinstance(verdict, (str, int, float, type(None))) else str(verdict)[:200],
                       "result_file": str(result_path), "result_sha256": sha256(result_path) if result_path.exists() else None, "gpu_after": gpu_snapshot()})
    atomic_write(run_dir / "provenance.json", provenance)
    return status, run_id, result, provenance


def _index(entries):
    return {x.get("id"): x for x in entries if isinstance(x, dict)}


def requirement_check(req, local, other_cache):
    """-> ("OK" | "WAIT" | "BLOCKED", reason) for one requires item."""
    if isinstance(req, str):
        req = {"id": req}
    pid = req.get("id")
    idx = local
    if req.get("queue"):
        qp = str(req["queue"])
        if qp not in other_cache:
            try:
                other_cache[qp] = _index(entries_of(load_queue(qp)))
            except Exception as exc:
                other_cache[qp] = exc
        idx = other_cache[qp]
        if isinstance(idx, Exception):
            return "WAIT", f"producer queue {qp} unreadable: {type(idx).__name__}"
    p = idx.get(pid)
    if p is None:
        return "BLOCKED", f"required producer {pid} does not exist" + (f" in {req.get('queue')}" if req.get("queue") else "")
    st = p.get("status", "PENDING")
    if st in WAITING:
        return "WAIT", f"producer {pid} {st}"
    allow = req.get("artifact_state", "READY")
    allow = [allow] if isinstance(allow, str) else list(allow)
    state = p.get("artifact_state") or "UNKNOWN"
    if req.get("run_id") and p.get("run_id") != req["run_id"]:
        return "BLOCKED", f"producer {pid} run_id {p.get('run_id')} != required {req['run_id']}"
    if req.get("result_sha256") and p.get("result_sha256") != req["result_sha256"]:
        return "BLOCKED", f"producer {pid} result_sha256 differs from the required digest"
    if state not in allow:
        return "BLOCKED", f"producer {pid} status {st} artifact_state {state} not in {allow}"
    if state != "READY" and not req.get("run_id"):
        return "BLOCKED", f"producer {pid} artifact_state {state} is accepted only with a run_id pin"
    return "OK", f"producer {pid} {st} {state}"


def _accepted(entry):
    return set(entry.get("allow_dependency_status", DEFAULT_ALLOW))


def dependency_blockers(entry, by_id, status, origin):
    """Dependencies of `entry` that are in a final status the entry does not accept: [(id, kind)], kind in
    RETRYABLE / DEFINITIVE / TRANSITIVE. `status` / `origin` give each entry's status and blocked_origin (possibly
    as they will be after the pass being computed). A missing dependency is not handled here (admission blocks it)."""
    out, allow = [], _accepted(entry)
    for d in entry.get("depends", []):
        if d not in by_id or status[d] in WAITING or status[d] in allow:
            continue
        if status[d] == "BLOCKED" and origin[d] == "dependency":
            kind = "TRANSITIVE"
        elif (by_id[d].get("taxonomy") == "TECHNICAL_FAILURE"
              and str(by_id[d].get("raw_status", "")).upper() not in {str(x).upper() for x in by_id[d].get("fail_statuses", [])}):
            kind = "RETRYABLE"                                  # crash, timeout, kill, no result: no verdict was reached
        else:
            kind = "DEFINITIVE"
        out.append((d, kind))
    return out


def reconcile_dependencies(queue):
    """Pure: -> (to_block: [(entry, fields)], to_unblock: [entry]) so that, once applied, no PENDING entry sits behind
    a dependency that can no longer satisfy it and no dependency-blocked entry stays blocked after its dependencies
    recovered. Computed to a fixed point on private copies of the statuses; the queue is not modified."""
    by_id = _index(queue)
    status = {i: e.get("status", "PENDING") for i, e in by_id.items()}
    origin = {i: e.get("blocked_origin") for i, e in by_id.items()}
    block, unblock = {}, {}
    for _ in range(2 * len(by_id) + 2):                         # each entry can change at most twice (see tests)
        changed = False
        for i, entry in by_id.items():
            blockers = dependency_blockers(entry, by_id, status, origin)
            if status[i] == "PENDING" and blockers:
                kinds = {k for _, k in blockers}
                kind = "DEPENDENCY_DEFINITIVE" if "DEFINITIVE" in kinds else "DEPENDENCY_RETRYABLE" if "RETRYABLE" in kinds else "DEPENDENCY_TRANSITIVE"
                block[i] = {"blocked_kind": kind,
                            "blocked_by": [{"id": d, "status": status[d], "run_id": by_id[d].get("run_id"), "kind": k} for d, k in blockers],
                            "blocked_reason": "dependency in a final status that is not accepted: " + ", ".join(f"{d}={status[d]} ({k.lower()})" for d, k in blockers)}
                was_blocked_before = unblock.pop(i, None) is not None
                if was_blocked_before and by_id[i].get("blocked_by") == block[i]["blocked_by"] and by_id[i].get("blocked_kind") == kind:
                    del block[i]                                # back to exactly the block it already carries: no change
                status[i], origin[i], changed = "BLOCKED", "dependency", True
            elif status[i] == "BLOCKED" and origin[i] == "dependency" and not blockers:
                if block.pop(i, None) is None:                  # not blocked in this same pass: a real un-block
                    unblock[i] = entry
                status[i], origin[i], changed = "PENDING", None, True
        if not changed:
            return [(by_id[i], f) for i, f in block.items()], list(unblock.values())
    raise RuntimeError("dependency reconciliation did not reach a fixed point")


BLOCK_FIELDS = ("blocked_origin", "blocked_kind", "blocked_by", "blocked_reason", "blocked_at", "taxonomy", "raw_status", "artifact_state")


def apply_reconciliation(queue, host=None):
    """Apply reconcile_dependencies to the queue in place. -> (blocked entries, unblocked entries)."""
    to_block, to_unblock = reconcile_dependencies(queue)
    for entry, fields in to_block:
        entry.update({"status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "DEPENDENCY_NOT_SATISFIED", "artifact_state": "NONE",
                      "blocked_origin": "dependency", "blocked_at": now(), **fields})
        if host:
            entry["worker_host"] = host
    for entry in to_unblock:
        entry.setdefault("block_history", []).append({**{k: entry.get(k) for k in BLOCK_FIELDS}, "unblocked_at": now()})
        for k in BLOCK_FIELDS:
            entry.pop(k, None)
        entry["status"] = "PENDING"
    return [e for e, _ in to_block], to_unblock


def admission(queue):
    """-> (first admissible PENDING entry or None, [(entry, reason)] entries that can never run -> BLOCKED)."""
    statuses = {x["id"]: x.get("status", "PENDING") for x in queue}
    local = _index(queue)
    other_cache, blocked = {}, []
    for entry in queue:
        if entry.get("status") != "PENDING":
            continue
        deps = entry.get("depends", [])
        missing = [d for d in deps if d not in statuses]
        if missing:
            blocked.append((entry, f"dependency {missing} does not exist in this queue")); continue
        if not all(statuses.get(d) in set(entry.get("allow_dependency_status", DEFAULT_ALLOW)) for d in deps):
            continue
        verdicts = [requirement_check(r, local, other_cache) for r in entry.get("requires", [])]
        bad = [r for v, r in verdicts if v == "BLOCKED"]
        if bad:
            blocked.append((entry, "; ".join(bad))); continue
        if any(v == "WAIT" for v, _ in verdicts):
            continue
        return entry, blocked
    return None, blocked


def choose(queue):
    """Legacy interface (pure): the first admissible PENDING entry, or None."""
    return admission(queue)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--coord", type=Path, required=True)
    ap.add_argument("--worker", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--poll-s", type=float, default=10)
    ap.add_argument("--max-runtime-s", type=float, default=43200)
    args = ap.parse_args()
    args.runtime.mkdir(parents=True, exist_ok=True)
    singleton = acquire_singleton([args.runtime / "worker.lock", str(args.queue.resolve()) + ".worker.lock"])  # noqa: F841 (held for the process lifetime)
    ledger = args.runtime / "runtime_registry.jsonl"
    started = time.monotonic()

    def beat(state="IDLE", pid=None, entry_id=None):
        try:
            (args.runtime / "heartbeat").write_text(now() + "\n")
            atomic_write(args.runtime / "heartbeat.json", {"at": now(), "state": state, "entry": entry_id or beat.entry, "child_pid": pid, "worker_pid": os.getpid(), "safeguards": SAFEGUARDS})
        except Exception:
            pass
    beat.entry = None
    beat()
    print(f"{now()} queue worker {args.worker} pid {os.getpid()} {SAFEGUARDS} queue {args.queue}", flush=True)
    while time.monotonic() - started < args.max_runtime_s:
        with QueueLock(args.queue):
            container = load_queue(args.queue)
            queue = entries_of(container)
            dep_blocked, dep_unblocked = apply_reconciliation(queue, socket.gethostname())
            entry, blocked = admission(queue)
            for b, reason in blocked:
                b.update({"status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "NOT_ADMITTED", "artifact_state": "NONE", "blocked_reason": reason, "blocked_at": now(), "worker_host": socket.gethostname()})
            if entry is not None:
                entry["status"] = "RUNNING"; entry["started_at"] = now(); entry["worker_host"] = socket.gethostname()
                if not entry.get("expect"):
                    entry["dispatch_warning"] = "no expect spec: artifact completeness not verified (artifact_state UNVERIFIED; cannot satisfy requires READY)"
            if entry is not None or blocked or dep_blocked or dep_unblocked:
                save_queue(args.queue, container)
        atomic_write(args.runtime / "queue.json", container)
        for b in dep_blocked:
            append_jsonl(ledger, {"experiment": b["id"], "status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "DEPENDENCY_NOT_SATISFIED", "artifact_state": "NONE",
                                  "blocked_kind": b.get("blocked_kind"), "blocked_by": b.get("blocked_by"), "reason": b.get("blocked_reason"), "at": now(), "safeguards": SAFEGUARDS})
        for b in dep_unblocked:
            append_jsonl(ledger, {"experiment": b["id"], "status": "PENDING", "event": "UNBLOCKED_DEPENDENCIES_RECOVERED", "at": now(), "safeguards": SAFEGUARDS})
        for b, reason in blocked:
            append_jsonl(ledger, {"experiment": b["id"], "status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "NOT_ADMITTED", "artifact_state": "NONE", "reason": reason, "at": now(), "safeguards": SAFEGUARDS})
        beat()
        if entry is None:
            time.sleep(args.poll_s)
            continue
        beat.entry = entry["id"]
        try:
            status, run_id, result, provenance = run_entry(entry, args, beat)
        except Exception as exc:
            status, run_id, result = "FAILED", None, None
            provenance = {"finished_at": now(), "result_sha256": None, "returncode": None, "taxonomy": "TECHNICAL_FAILURE", "raw_status": "WORKER_EXCEPTION", "artifact_state": "NONE", "error": f"{type(exc).__name__}: {exc}"}
        beat.entry = None
        update = {"status": status, "run_id": run_id, "finished_at": provenance["finished_at"], "result_sha256": provenance.get("result_sha256"), "returncode": provenance.get("returncode"),
                  "raw_status": provenance.get("raw_status"), "taxonomy": provenance.get("taxonomy"), "artifact_state": provenance.get("artifact_state")}
        for k in ("killed", "verified", "verify_report", "source_identity_rc", "preflight_rc", "error", "note"):
            if provenance.get(k) is not None:
                update[k] = provenance[k]
        with QueueLock(args.queue):
            container = load_queue(args.queue)
            queue = entries_of(container)
            current = next((x for x in queue if x.get("id") == entry["id"]), None)
            if current is not None:
                current.update(update)
                save_queue(args.queue, container)
        atomic_write(args.runtime / "queue.json", container)
        append_jsonl(ledger, {"experiment": entry["id"], "status": status, "run_id": run_id, "raw_status": update["raw_status"], "taxonomy": update["taxonomy"], "artifact_state": update["artifact_state"], "entry_missing_at_finish": current is None, "result": result, "provenance": provenance})
        beat()
        time.sleep(1)


if __name__ == "__main__":
    main()

===== FILE experiments/r9/qlive.py =====
#!/usr/bin/env python3
"""Is a job of a queue lane still alive although its worker is not? (operations review LO-07: a child process that
outlived its worker must never be duplicated.) Two independent signs, either one is enough:
  - the lane's job lock (<runtime>/job.lock, safeguards v3): the job's processes inherit its descriptor, the kernel
    keeps the flock while any of them lives;
  - the process group / session of the last child the worker reported in <runtime>/heartbeat.json (every worker
    version starts the job in its own session, so group id = session id = that pid) still has a member in /proc.
A reused pid can only make this answer "alive" (refusal), never "dead".
usage (diagnostic): qlive.py RUNTIME_DIR   -> prints the reasons, exit 1 if alive, 0 if not"""
import fcntl
import json
import os
import sys


def group_members(pgid: int, proc: str = "/proc") -> list[int]:
    """Pids whose process group or session is `pgid` (from /proc when there is one), else [pgid] when the group
    still answers a null signal (portable), else []."""
    out = []
    try:
        names = os.listdir(proc)
    except OSError:
        names = []
    for name in names:
        if not name.isdigit():
            continue
        try:
            stat = open(f"{proc}/{name}/stat").read()
            fields = stat[stat.rindex(")") + 2:].split()          # state ppid pgrp session ...
            if int(fields[2]) == pgid or int(fields[3]) == pgid:
                out.append(int(name))
        except (OSError, ValueError, IndexError):
            continue
    if not out:
        try:
            os.killpg(pgid, 0)
            out.append(pgid)
        except PermissionError:
            out.append(pgid)                                    # it exists and is not ours: alive
        except (ProcessLookupError, OSError):
            pass
    return out


def alive_reasons(runtime: str, proc: str = "/proc") -> list[str]:
    reasons = []
    lock = os.path.join(runtime, "job.lock")
    if os.path.exists(lock):
        with open(lock, "a+") as f:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except OSError:
                reasons.append(f"job lock {lock} is held by a living process")
    recs = _job_records(runtime)
    lane = next((r["lane"] for r in recs if isinstance(r.get("lane"), str)), os.path.basename(os.path.normpath(runtime)))   # the worker's own name for the lane
    scopes = lane_scopes(lane, supervised=any(r.get("job_scope") == "systemd" for r in recs))
    if scopes:
        reasons.append(f"control groups of this lane still hold processes: {scopes[:4]}")
    for hb in _job_records(runtime):
        pid = hb.get("child_pid")
        if isinstance(pid, int) and pid > 1:
            members = group_members(pid, proc)
            if members and not any(str(pid) in r for r in reasons):
                reasons.append(f"process group {pid} of entry {hb.get('entry')} has living members {members[:8]}")
    return reasons


def lane_token(lane: str) -> str:
    import hashlib
    return hashlib.sha256(lane.encode()).hexdigest()[:12]          # the worker's own formula (scripts/queue_worker.py lane_token)


def lane_scopes(lane: str, supervised: bool = False) -> list[str]:
    """Active systemd user scopes of the lane's jobs (safeguards v3 with --job-scope systemd). When the lane's worker
    recorded that it supervises by scopes (`supervised`) and the manager cannot be asked, the answer is UNKNOWN and is
    returned as a living sign (fail closed: second review round 2). Without that record, [] (the other signs decide)."""
    import subprocess
    env = dict(os.environ); env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    try:
        r = subprocess.run(["systemctl", "--user", "list-units", "--type=scope", "--all", "--no-legend", "--plain", f"upb*-{lane_token(lane)}-*.scope"], capture_output=True, text=True, timeout=15, env=env)
        if r.returncode != 0:
            raise OSError(r.stderr.strip()[:120])
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"UNKNOWN: the user manager did not answer ({type(exc).__name__}: {exc})"] if supervised else []
    return [f.split()[0] for f in r.stdout.splitlines() if len(f.split()) >= 3 and f.split()[2] in ("active", "activating", "deactivating")]


def boot_time(proc: str = "/proc") -> float | None:
    try:
        for line in open(f"{proc}/stat"):
            if line.startswith("btime "):
                return float(line.split()[1])
    except OSError:
        pass
    return None


def death_evidence(runtime: str, entry: dict, proc: str = "/proc") -> str | None:
    """Positive evidence that the job of a RUNNING entry is dead (second infrastructure review: an absent heartbeat
    is not evidence). Either the machine booted after the entry started (nothing survives a boot), or the heartbeat
    names THIS entry with a child whose process group has no member left. None = no evidence: do not recover."""
    import datetime as dt
    bt, started = boot_time(proc), entry.get("started_at")
    if bt and started:
        try:
            if dt.datetime.fromisoformat(started).timestamp() < bt:
                return "the machine booted after the entry started"
        except ValueError:
            pass
    recs = _job_records(runtime)
    supervised = any(r.get("job_scope") == "systemd" for r in recs)
    for hb in recs:
        pid = hb.get("child_pid")
        if hb.get("entry") == entry.get("id") and isinstance(pid, int) and pid > 1:
            if group_members(pid, proc):
                return None
            if supervised:                                      # the recorded pid is the scope's client: the control group decides
                lane = next((r["lane"] for r in recs if isinstance(r.get("lane"), str)), os.path.basename(os.path.normpath(runtime)))   # as alive_reasons: never the empty lane, whose pattern matches nothing
                if lane_scopes(lane, supervised=True):
                    return None
                return f"process group {pid} and every control group of the lane are empty"
            return f"process group {pid} of this entry has no member left"
    return None


def _job_records(runtime: str) -> list[dict]:
    """The last job the lane's worker started: last_job.json (safeguards v3, survives a worker restart), then the
    heartbeat (every version; a restarted worker overwrites it)."""
    out = []
    for name in ("last_job.json", "heartbeat.json"):
        try:
            rec = json.load(open(os.path.join(runtime, name)))
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict):                               # a file holding anything else describes nothing
            out.append(rec)
    return out


def runtime_of(queue_path: str) -> str:
    """Default runtime directory of a campaign lane's queue file (start_worker.sh layout)."""
    name = os.path.basename(queue_path)
    lane = name[len("campaign_20261209_"):-len(".json")] if name.startswith("campaign_20261209_") and name.endswith(".json") else name
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(queue_path))))), "worker-runtime", lane)


if __name__ == "__main__":
    r = alive_reasons(sys.argv[1])
    print("\n".join(r) or "no living job")
    raise SystemExit(1 if r else 0)


END-OF-BUNDLE-MARKER-7Q4: confirm in your first line that you can see this marker (otherwise the input was truncated and you must say so).