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
queues = sorted({q for q, _ in order})
released_marker = f"released_by_gate:{tag}"


def load(path):
    return json.load(open(path))


def busy() -> bool:
    for q in queues:
        for e in load(q):
            if e["status"] == "RUNNING":
                return True
            if e["status"] == "PENDING" and e.get("gate") == released_marker:
                return True                      # released, the worker has not picked it up yet
    return False


def release_next() -> str | None:
    for path, eid in order:
        with open(path + ".lock", "a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            q = load(path)
            for e in q:
                if e["id"] == eid and e["status"] == "HELD" and e.get("held_reason") == tag:
                    e["status"], e["gate"] = "PENDING", released_marker
                    e.pop("held_reason", None)
                    tmp = path + ".gate.tmp"
                    with open(tmp, "w") as f:
                        f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
                    os.replace(tmp, path)
                    return eid
    return None


def remaining() -> int:
    held = {(q, e["id"]) for q in queues for e in load(q) if e["status"] == "HELD" and e.get("held_reason") == tag}
    return sum((q, i) in held for q, i in order)


if __name__ == "__main__":
    quiet = 0
    while remaining():
        quiet = 0 if busy() else quiet + 1
        if quiet >= 2 or (once and not busy()):  # two quiet ticks: a worker between two entries is not "idle"
            eid = release_next()
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "released", eid, flush=True)
            quiet = 0
        if once:
            break
        time.sleep(tick)
    print("gate finished: nothing left to release", flush=True)
