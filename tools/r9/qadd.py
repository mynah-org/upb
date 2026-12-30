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
sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "standalone"))
from cmdrender import validate_command          # noqa: E402  (worker .format pass: refuse doomed entries at queue-add time)
for _e in new:
    if isinstance(_e, dict):
        for _field in ("command", "result_file", "preflight", "source_identity"):
            _v = _e.get(_field)
            if isinstance(_v, str):
                _problems = validate_command(_v)
                if _problems:
                    sys.exit(f"entry {_e.get('id')!r} field {_field!r} would die at worker dispatch: {'; '.join(_problems)}")
with open(path + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(path))
    have = {x["id"] for x in q if isinstance(x, dict) and isinstance(x.get("id"), str)}        # malformed items carry no usable id
    bad = [e for e in new if not isinstance(e, dict) or not isinstance(e.get("id"), str) or not isinstance(e.get("status"), str)]
    if bad:
        sys.exit(f"{len(bad)} new entries are malformed (an object with a string id and a status is required): nothing added")
    dup = [e["id"] for e in new if e["id"] in have]
    if dup:
        sys.exit(f"duplicate ids {dup}")
    known = have | {e["id"] for e in new}
    missing = sorted({d for e in new for d in e.get("depends", []) if d not in known})
    if missing:
        sys.exit(f"unknown dependencies {missing}")
    tmp = path + ".qadd.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(q + new, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)
    print("added", [e["id"] for e in new], "queue length", len(q) + len(new))
