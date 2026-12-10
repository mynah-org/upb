#!/usr/bin/env python3
"""Remove the `depends` of PENDING entries that only expressed ORDER between independent stages (worker lock
convention; the previous value is kept in the entry's `depends_history` with the reason; a copy of the queue file is
written beside it first). Written 2026-12-10 for worker 2, whose worker (safeguards v1) never marks an entry behind
a failed dependency: there a stage whose smoke fails leaves its gate PENDING for ever, and a later stage that waits
for "the previous gate, whatever its outcome" would wait for ever with it. The order is given by the list (the
worker starts the first admissible entry), so the dependency is not needed for it.
Refuses anything but PENDING entries, and refuses to remove a dependency on an entry of the SAME stage prefix
(a smoke -> gate -> training chain must stay): each id is given with the dependency to drop, ID:DEPENDENCY.
usage: qundepend.py QUEUE.json REASON ID:DEPENDENCY [ID:DEPENDENCY ...]"""
import fcntl
import json
import os
import shutil
import sys
import time


def stage_of(i: str) -> str:
    return "-".join(i.split("-")[:2])


def main(argv: list[str]) -> int:
    path, reason, pairs = os.path.realpath(argv[0]), argv[1], [x.split(":", 1) for x in argv[2:]]
    if not pairs or not reason.strip():
        print(__doc__, file=sys.stderr)
        return 2
    with open(path + ".lock", "a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        q = json.load(open(path))
        by = {e["id"]: e for e in q}
        for i, d in pairs:
            e = by.get(i)
            if e is None or e.get("status") != "PENDING":
                print(f"{i}: not a PENDING entry of this queue", file=sys.stderr); return 5
            if e.get("depends") != [d]:
                print(f"{i}: depends is {e.get('depends')}, not exactly [{d}]", file=sys.stderr); return 5
            if stage_of(i) == stage_of(d):
                print(f"{i}: {d} is an entry of its own stage; that dependency stays", file=sys.stderr); return 5
        shutil.copy2(path, f"{path}.before_qundepend_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
        for i, d in pairs:
            by[i].setdefault("depends_history", []).append({"depends": by[i]["depends"], "allow_dependency_status": by[i].get("allow_dependency_status"), "reason": reason})
            by[i]["depends"] = []
        tmp = path + ".qundepend.tmp"
        with open(tmp, "w") as f:
            f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n"); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    print("order-only dependencies removed:", [i for i, _ in pairs])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
