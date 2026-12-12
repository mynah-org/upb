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
  9. the start budget is not used up: at most MAX_STARTS starts while no entry COMPLETED A NEW RUN in between (an
     (id, run_id) pair never seen before in a completed status; a BLOCKED entry, a removed entry or a retry that
     has not run yet is not progress). There is no time window: after the third start without progress the keeper
     stays in attention until an entry completes a new run or a person removes keeper_state.json.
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
import math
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
        f = line.split()                                      # "1: FLOCK ADVISORY WRITE 1234 103:02:5678 0 EOF"; a waiter is "1: -> FLOCK ..."
        if len(f) >= 6 and f[1] == "FLOCK" and f[5] == want:  # a HELD flock on exactly this file (not a waiter, not a POSIX lock)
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


def completed(entries):
    """The runs that completed, as short digests of (id, run_id): BLOCKED, HELD, PENDING and a status without a run
    are not in it."""
    return sorted({hashlib.sha256(json.dumps([x["id"], str(x.get("run_id"))]).encode()).hexdigest()[:16]
                   for x in entries if x.get("status") in RAN and x.get("run_id")})


def load_state(rt):
    """-> (state, None) or (None, reason). A missing file is an empty state; an unreadable or malformed one is NOT."""
    p = Path(rt) / "keeper_state.json"
    try:
        s = json.loads(p.read_text())
    except FileNotFoundError:
        return {"starts": [], "seen": []}, None
    except (OSError, ValueError) as e:
        return None, f"keeper_state.json unreadable ({type(e).__name__}): remove it by hand after looking at the worker"
    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    ok = (isinstance(s, dict) and isinstance(s.get("starts", []), list) and all(num(x) for x in s.get("starts", []))
          and isinstance(s.get("seen", []), list) and all(isinstance(x, str) for x in s.get("seen", [])) and num(s.get("wait_since", 0)))
    if not ok:
        return None, "keeper_state.json malformed: remove it by hand after looking at the worker"
    s.setdefault("starts", []); s.setdefault("seen", [])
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
        return "attention", (f"the last heartbeat says a job was RUNNING ({hb.get('entry')}) when the worker went away. Confirm the job is dead and resolve its "
                             f"queue entry (qrecover.py / qstale.py); THEN move {rt / 'heartbeat.json'} aside: the keeper does not clear it by itself"), state, None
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
    done = completed(entries)
    if set(done) - set(state["seen"]):                        # a run never seen before completed: progress, the budget starts again
        state["starts"] = []; state["seen"] = sorted(set(state["seen"]) | set(done)); state["_dirty"] = True
    if len(state["starts"]) >= MAX_STARTS:
        return "attention", f"{len(state['starts'])} starts and no entry completed a new run since: not started again (move keeper_state.json aside to reset, after looking at the worker)", state, None
    return "start", nxt, state, None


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
        stop = stop_file(args)                                # a stop created while this round was deciding
        if stop:
            return "stopped", f"stop file {stop} appeared before the start (nothing started, nothing counted)"
        state["starts"] = state["starts"] + [now]
        QW.atomic_write(rt / "keeper_state.json", state)      # recorded BEFORE the start: a start that hangs or fails still counts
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
    # every path is made absolute HERE, before the change of directory below gives relative ones another meaning
    args.runtime, args.queue, args.proc_locks = str(rt), str(Path(args.queue).resolve()), os.path.abspath(args.proc_locks)
    args.machine_stop = os.path.abspath(args.machine_stop) if args.machine_stop else None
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
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now))} {decision}: {detail}")     # dated: the cron log shows every round
    return 0


if __name__ == "__main__":
    sys.exit(main())
