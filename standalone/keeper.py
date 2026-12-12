#!/usr/bin/env python3
"""Keeper of one standalone queue worker (cron, every 10 minutes; runs on the worker, needs no other machine).

It starts the queue worker when, and only when, all of this holds; otherwise it does nothing and says why:
  1. no other keeper is running (non-blocking flock on <runtime>/keeper.lock);
  2. no stop file exists: <runtime>/KEEPER_STOP (this queue) or <upb-runtime>/KEEPER_STOP (the machine) — a manual
     stop, pause or maintenance state is a file somebody created, and only that person removes it;
  3. no queue worker holds <queue>.worker.lock (the worker's own singleton lock: a healthy worker is never touched);
  4. no tmux session of the worker exists (a session without the lock is a worker starting or stopping: wait);
  5. the queue file parses and no entry is RUNNING. An entry left RUNNING by a dead worker is an ORPHAN: this tool
     never decides what happened to it (experiments/r9/qrecover.py and qstale.py do, by a person or a reviewed
     rule) and never starts a worker beside it — whether its job is still alive or not;
  6. the queue holds an entry the worker would admit now (queue_worker.admission on a copy, after the dependency
     pass; HELD is never admissible; nothing is written to the queue);
  7. the disk has the free space the launchers require (UPB_MIN_FREE_GB);
  8. the start budget is not used up: at most MAX_STARTS starts within WINDOW_S while no entry reached a final
     status in between (a worker that dies at once is not restarted for ever).
The keeper never edits the queue, never kills, never runs an entry and never accounts GPU time: the worker and the
launchers' own guards (gate, budget, disk, dependencies) stay the only path to a job. Any doubt = no start.
Every decision other than "healthy" / "nothing to do" is appended to <runtime>/keeper_decisions.jsonl; a decision
that needs a person also writes <runtime>/KEEPER_ATTENTION (removed at the next healthy or started round).
Disable: touch <runtime>/KEEPER_STOP. Uninstall: remove the cron line (docs/STANDALONE.md, "Keeper").
usage: keeper.py --queue Q.json --runtime DIR --name NAME [--start-cmd CMD] [--min-free-gb N] [--dry-run]
exit 0 always when the decision was taken (the decision is the output); 2 on a usage error."""
import argparse
import copy
import fcntl
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import queue_worker as QW  # noqa: E402

MAX_STARTS = 3
WINDOW_S = 3600.0
FINAL = QW.TERMINAL | {"COMPLETE", "COMPLETE_EXPLORATORY", "COMPLETE_EXPLORATORY_NEGATIVE", "COMPLETE_NEGATIVE"}


def lock_free(path):
    """True when nobody holds an exclusive flock on `path` (the lock is taken and released at once)."""
    with open(path, "a+") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return True


def session_exists(name):
    try:
        return subprocess.run(["tmux", "has-session", "-t", f"=upb-{name}"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return None                                           # unknown: the caller fails closed


def read_queue(path):
    """-> (entries, None) or (None, reason). Read under the queue editors' lock, never written."""
    try:
        with QW.QueueLock(path):
            entries = QW.entries_of(QW.load_queue(path))
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"queue unreadable: {type(e).__name__}: {e}"
    if not isinstance(entries, list) or any(not isinstance(x, dict) or not isinstance(x.get("id"), str) for x in entries):
        return None, "queue malformed: entries must be objects with a string id"
    ids = [x["id"] for x in entries]
    if len(set(ids)) != len(ids):
        return None, "queue malformed: duplicate entry ids"
    return entries, None


def admissible(entries):
    """Id of the entry a worker would start now, or None. Works on a copy: the queue is not changed."""
    q = copy.deepcopy(entries)
    QW.apply_reconciliation(q, None)
    entry, _ = QW.admission(q)
    return None if entry is None else entry["id"]


def decide(args, now=None, session=session_exists, free_gb=None):
    """-> (decision, detail). Pure apart from reading files; `start` is the only decision that leads to an action."""
    now = time.time() if now is None else now
    rt = Path(args.runtime)
    for stop in (rt / "KEEPER_STOP", rt.parent.parent / "KEEPER_STOP"):
        if stop.exists():
            return "stopped", f"stop file {stop}"
    if not lock_free(str(Path(args.queue).resolve()) + ".worker.lock") or not lock_free(rt / "worker.lock"):
        return "healthy", "a queue worker holds the worker lock"
    s = session(args.name)
    if s is None:
        return "attention", "tmux could not be asked whether the worker's session exists"
    if s:
        return "wait", f"session upb-{args.name} exists without the worker lock (starting or stopping)"
    entries, err = read_queue(args.queue)
    if err:
        return "attention", err
    orphans = [x["id"] for x in entries if x.get("status") == "RUNNING"]
    if orphans:
        return "attention", f"entries left RUNNING with no worker (orphans; resolve with qrecover.py / qstale.py): {orphans[:5]}"
    try:
        nxt = admissible(entries)
    except Exception as e:                                    # an entry the admission code cannot read: no start
        return "attention", f"admission failed: {type(e).__name__}: {e}"
    if nxt is None:
        return "idle", "no admissible entry"
    free = shutil.disk_usage(rt).free / 2**30 if free_gb is None else free_gb
    if free < args.min_free_gb:
        return "attention", f"free space {free:.0f} GiB under the {args.min_free_gb:g} GiB line"
    state = load_state(rt)
    done = sum(1 for x in entries if x.get("status") in FINAL)
    recent = [t for t, d in state.get("starts", []) if now - t < WINDOW_S and d == done]
    if len(recent) >= MAX_STARTS:
        return "attention", f"{len(recent)} starts in the last {WINDOW_S / 60:.0f} minutes and no entry finished: not started again"
    return "start", nxt


def load_state(rt):
    try:
        s = json.loads((Path(rt) / "keeper_state.json").read_text())
        return s if isinstance(s, dict) and isinstance(s.get("starts", []), list) else {}
    except (OSError, ValueError):
        return {}


def record(rt, decision, detail, now):
    rt = Path(rt)
    with open(rt / "keeper_decisions.jsonl", "a") as f:
        f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "decision": decision, "detail": detail}, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--start-cmd", default=None, help="default: bash standalone/start_worker.sh NAME")
    ap.add_argument("--min-free-gb", type=float, default=float(os.environ.get("UPB_MIN_FREE_GB", "100")))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    rt = Path(args.runtime)
    if not rt.is_dir() or not os.path.isfile(args.queue):
        print(f"keeper: {args.runtime} or {args.queue} does not exist: nothing is created here", file=sys.stderr)
        return 2
    kl = open(rt / "keeper.lock", "a+")
    try:
        fcntl.flock(kl.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 0                                              # another keeper is deciding
    now = time.time()
    decision, detail = decide(args, now)
    att = rt / "KEEPER_ATTENTION"
    if decision == "start" and not args.dry_run:
        entries, _ = read_queue(args.queue)
        done = sum(1 for x in entries or [] if x.get("status") in FINAL)
        state = load_state(rt)
        state["starts"] = [[t, d] for t, d in state.get("starts", []) if now - t < 24 * 3600][-50:] + [[now, done]]
        QW.atomic_write(rt / "keeper_state.json", state)      # recorded BEFORE the start: a start that hangs still counts
        cmd = shlex.split(args.start_cmd) if args.start_cmd else ["bash", os.path.join(os.path.dirname(os.path.abspath(__file__)), "start_worker.sh"), args.name]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, pass_fds=())
            detail = f"next {detail}; start rc {r.returncode}: {(r.stdout + r.stderr).strip()[-200:]}"
        except (OSError, subprocess.SubprocessError) as e:
            decision, detail = "attention", f"start command failed: {type(e).__name__}: {e}"
    if decision not in ("healthy", "idle"):
        record(rt, decision + ("(dry-run)" if args.dry_run else ""), detail, now)
    if decision == "attention":
        att.write_text(detail + "\n")
    elif decision in ("healthy", "start") and att.exists() and not args.dry_run:
        att.unlink()
    print(f"{decision}: {detail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
