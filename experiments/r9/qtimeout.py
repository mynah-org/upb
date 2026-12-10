#!/usr/bin/env python3
"""Set the time limit of queue entries that are not running, under the worker's lock convention; the previous
value is kept in `timeout_history` with the reason. usage: qtimeout.py QUEUE.json SECONDS REASON ID..."""
import fcntl
import json
import os
import sys

path, seconds, reason, ids = sys.argv[1], int(sys.argv[2]), sys.argv[3], set(sys.argv[4:])
path = os.path.realpath(path)          # one lock file per queue (the worker resolves the path too)
with open(path + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(path))
    done = []
    for e in q:
        if not isinstance(e, dict) or not isinstance(e.get("id"), str):
            continue                                # a malformed item is the worker's to quarantine; it is never edited here
        if e["id"] in ids:
            if e.get("status") == "RUNNING":
                sys.exit(f"{e['id']} is RUNNING: not changed")
            e.setdefault("timeout_history", []).append({"timeout_s": e.get("timeout_s"), "reason": reason})
            e["timeout_s"] = seconds
            done.append(e["id"])
    missing = ids - set(done)
    if missing:
        sys.exit(f"unknown ids {sorted(missing)}")
    tmp = path + ".qtimeout.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)
    print("timeout", seconds, "for", done)
