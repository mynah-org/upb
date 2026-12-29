#!/usr/bin/env python3
"""Prefix the command of non-running queue entries with an environment assignment (worker lock convention).
The previous command is kept in the entry's `command_history` with the reason.
usage: qenv.py QUEUE.json REASON 'NAME=VALUE' ID [ID...]"""
import fcntl
import json
import os
import re
import sys

path, reason, assign, ids = sys.argv[1], sys.argv[2], sys.argv[3], set(sys.argv[4:])
path = os.path.realpath(path)          # one lock file per queue, whatever spelling of the path is given (the worker resolves it too)
if not re.fullmatch(r"[A-Z_][A-Z0-9_]*=[A-Za-z0-9_./:-]*", assign):
    sys.exit("assignment must be NAME=VALUE without quotes, spaces or braces")
with open(path + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(path))
    done = []
    for e in q:
        if not isinstance(e, dict) or not isinstance(e.get("id"), str):
            continue                                # a malformed item is the worker's to quarantine; it is never edited here
        if e["id"] in ids:
            if e["status"] == "RUNNING":
                sys.exit(f"{e['id']} is RUNNING: not edited")
            e.setdefault("command_history", []).append({"command": e["command"], "reason": reason})
            e["command"] = f"{assign} {e['command']}"
            done.append(e["id"])
    if set(done) != ids:
        sys.exit(f"unknown ids {sorted(ids - set(done))}")
    tmp = path + ".qenv.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)
    print("edited", done)
