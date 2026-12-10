#!/usr/bin/env python3
"""Append entries to a queue under the worker's lock convention (exclusive flock on <queue>.lock, atomic replace).
Refuses duplicate ids. usage: qadd.py QUEUE.json < entries.json"""
import fcntl
import json
import os
import sys

path = sys.argv[1]
path = os.path.realpath(path)          # one lock file per queue, whatever spelling of the path is given (the worker resolves it too)
new = json.load(sys.stdin)
with open(path + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(path))
    dup = [e["id"] for e in new if e["id"] in {x["id"] for x in q}]
    if dup:
        sys.exit(f"duplicate ids {dup}")
    known = {x["id"] for x in q} | {e["id"] for e in new}
    missing = sorted({d for e in new for d in e.get("depends", []) if d not in known})
    if missing:
        sys.exit(f"unknown dependencies {missing}")
    tmp = path + ".qadd.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(q + new, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)
    print("added", [e["id"] for e in new], "queue length", len(q) + len(new))
