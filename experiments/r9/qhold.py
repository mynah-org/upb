#!/usr/bin/env python3
"""Put PENDING entries on HELD with a recorded reason (worker lock convention). usage: qhold.py QUEUE.json REASON ID [ID...]"""
import fcntl
import json
import os
import sys

path, reason, ids = sys.argv[1], sys.argv[2], set(sys.argv[3:])
path = os.path.realpath(path)          # one lock file per queue, whatever spelling of the path is given (the worker resolves it too)
with open(path + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(path))
    done = []
    for e in q:
        if not isinstance(e, dict) or not isinstance(e.get("id"), str):
            continue                                # a malformed item is the worker's to quarantine; it is never edited here
        if e["id"] in ids:
            if e["status"] != "PENDING":
                sys.exit(f"{e['id']} is {e['status']}: only PENDING entries can be held")
            e["status"], e["held_reason"] = "HELD", reason
            done.append(e["id"])
    if set(done) != ids:
        sys.exit(f"unknown ids {sorted(ids - set(done))}")
    tmp = path + ".qhold.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)
    print("held", done)
