#!/usr/bin/env python3
"""Change the dependencies of entries that have not started (worker lock convention: exclusive flock on <queue>.lock,
atomic replace). For repairing a chain whose next block waits on an entry that may never reach a final state. Only
PENDING or HELD entries; the previous dependencies are kept in the entry's `depends_history` with the reason; every
new dependency must exist in the queue. Nothing else of an entry is touched.
usage: qredepend.py QUEUE.json REASON ID NEW_DEP[,NEW_DEP...] ALLOW[,ALLOW...]  [ID NEW_DEPS ALLOW ...]"""
import fcntl
import json
import os
import sys
import time

path, reason, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
if len(rest) % 3 or not rest:
    sys.exit(__doc__)
changes = {rest[i]: (rest[i + 1].split(","), rest[i + 2].split(",")) for i in range(0, len(rest), 3)}
with open(path + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(path))
    ids = {e["id"] for e in q}
    done = []
    for e in q:
        if e["id"] not in changes:
            continue
        deps, allow = changes[e["id"]]
        if e["status"] not in ("PENDING", "HELD"):
            sys.exit(f"{e['id']} is {e['status']}: not changed (nothing was written)")
        missing = [d for d in deps if d not in ids]
        if missing or e["id"] in deps:
            sys.exit(f"{e['id']}: unknown or circular dependency {missing or deps} (nothing was written)")
        e.setdefault("depends_history", []).append({"depends": e.get("depends"), "allow_dependency_status": e.get("allow_dependency_status"), "reason": reason,
                                                    "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        e["depends"], e["allow_dependency_status"] = deps, allow
        done.append(e["id"])
    if sorted(done) != sorted(changes):
        sys.exit(f"not in the queue: {sorted(set(changes) - set(done))} (nothing was written)")
    tmp = path + ".qredepend.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    print("re-depended", done)
