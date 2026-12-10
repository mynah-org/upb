#!/usr/bin/env python3
"""One GPU workload per machine across several queue lanes, without a coordinator outside the machine.

Entries listed in ORDER.json ([[queue_path, id], ...]) are expected to be HELD with the reason TAG. Every TICK
seconds: if no entry of any listed queue is RUNNING and none is PENDING-and-released-by-this-gate, the next listed
entry that is still HELD with TAG is set back to PENDING (worker lock convention: exclusive flock on <queue>.lock,
atomic replace). Entries held for another reason, or already run, are skipped. The gate keeps no state of its own:
it can be killed and restarted at any time (cron @reboot does that after a power cut). It exits when no listed
entry is HELD with TAG any more.

usage: serial_gate.py ORDER.json [--tag SERIAL] [--tick 60] [--once]"""
import fcntl
import json
import os
import sys
import time

args = sys.argv[1:]
order = json.load(open(args[0]))
tag = args[args.index("--tag") + 1] if "--tag" in args else "SERIAL"
tick = int(args[args.index("--tick") + 1]) if "--tick" in args else 60
once = "--once" in args
order = [[os.path.realpath(q), i] for q, i in order]        # one lock file per queue (the worker resolves the path too)
queues = sorted({q for q, _ in order})
# the worker's default when an entry states no allow-list (scripts/queue_worker.py DEFAULT_ALLOW; equality is tested)
DEFAULT_ALLOW = ["PASS", "FAIL", "INCONCLUSIVE", "COMPLETE", "COMPLETE_EXPLORATORY", "COMPLETE_EXPLORATORY_NEGATIVE", "COMPLETE_NEGATIVE", "COMPLETE_HISTORY"]
released_marker = f"released_by_gate:{tag}"


def load(path):
    """A queue file that does not exist (yet) is an empty lane, not a reason for the gate to die at boot."""
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def runnable(entry, queue) -> bool:
    """Every dependency (same queue file, the worker's rule) is in a status the entry accepts."""
    by_id = {e["id"]: e["status"] for e in queue}
    return all(by_id.get(d) in entry.get("allow_dependency_status", DEFAULT_ALLOW) for d in entry.get("depends", []))


def dead(entry, queue) -> bool:
    """A dependency ended in a status the entry does not accept: it can never run as it stands."""
    by_id = {e["id"]: e["status"] for e in queue}
    live = ("PENDING", "RUNNING", "HELD")                    # anything else is an outcome; if not accepted, it is final
    return any(by_id.get(d) not in live and by_id.get(d) not in entry.get("allow_dependency_status", DEFAULT_ALLOW)
               for d in entry.get("depends", []))


def busy() -> bool:
    for q in queues:
        queue = load(q)
        for e in queue:
            if e["status"] == "RUNNING":
                return True
            if e["status"] == "PENDING" and e.get("gate") == released_marker and not dead(e, queue):
                return True                      # released, the worker has not picked it up yet (or it waits for a
                                                 # dependency that can still pass). An entry behind a FAILED dependency
                                                 # can never start: it must not keep the machine idle (2026-12-10)
    return False


def release_next() -> str | None:
    for path, eid in order:
        with open(path + ".lock", "a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            q = load(path)
            for e in q:
                if e["id"] == eid and e["status"] == "HELD" and e.get("held_reason") == tag:
                    if dead(e, q):
                        continue                 # stays HELD: releasing it would only park it behind a failed dependency
                    e["status"], e["gate"] = "PENDING", released_marker
                    e.pop("held_reason", None)
                    tmp = path + ".gate.tmp"
                    with open(tmp, "w") as f:
                        f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
                    os.replace(tmp, path)
                    return eid
    return None


def remaining() -> int:
    """Listed entries still HELD with the tag that could be released (not behind a failed dependency)."""
    n = 0
    for q in queues:
        queue = load(q)
        held = {e["id"] for e in queue if e["status"] == "HELD" and e.get("held_reason") == tag and not dead(e, queue)}
        n += sum(path == q and i in held for path, i in order)
    return n


if __name__ == "__main__":
    # one gate per ORDER file: a second instance (cron @reboot beside a hand-started one) could release two entries
    _single = open(os.path.realpath(args[0]) + ".gate.lock", "a+")
    try:
        fcntl.flock(_single.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another serial gate holds", os.path.realpath(args[0]) + ".gate.lock", flush=True)
        raise SystemExit(3)
    quiet = 0
    while remaining():
        quiet = 0 if busy() else quiet + 1
        if quiet >= 2 or (once and not busy()):  # two quiet ticks: a worker between two entries is not "idle"
            eid = release_next()
            if eid is None:
                break
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "released", eid, flush=True)
            quiet = 0
        if once:
            break
        time.sleep(tick)
    print("gate finished: nothing left to release", flush=True)
