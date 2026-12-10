#!/usr/bin/env python3
"""Resolve entries that a dead worker left RUNNING and that must NOT be started again (an obsolete historical entry,
or one whose result is already there): RUNNING -> HELD with a recorded reason. HELD is a decision: no worker, gate,
retry or recovery ever runs it; its dependents wait. The previous state is kept in the entry's `interruptions`.
Refused while a worker holds the queue (exit 3) or a job of the lane is alive (exit 4, qlive.py). A copy of the
queue file is written beside it first (<queue>.before_qstale_<stamp>). Nothing is deleted.
usage: qstale.py QUEUE.json REASON [--runtime DIR] ID [ID ...]"""
import fcntl
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qlive  # noqa: E402


def main(argv: list[str]) -> int:
    path, reason, rest = os.path.realpath(argv[0]), argv[1], argv[2:]
    runtime = qlive.runtime_of(path)
    if rest[:1] == ["--runtime"]:
        runtime, rest = rest[1], rest[2:]
    ids = set(rest)
    if not ids or not reason.strip():
        print(__doc__, file=sys.stderr)
        return 2
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    with open(path + ".worker.lock", "a+") as wl:
        try:
            fcntl.flock(wl.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f"a worker holds {path}.worker.lock: queue not touched", file=sys.stderr)
            return 3
        alive = qlive.alive_reasons(runtime)
        if alive:
            print(f"a job of this lane is alive ({'; '.join(alive)}): queue not touched", file=sys.stderr)
            return 4
        with open(path + ".lock", "a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            q = json.load(open(path))
            found = [e for e in q if isinstance(e, dict) and e.get("id") in ids]
            bad = [f"{e['id']} is {e.get('status')}" for e in found if e.get("status") != "RUNNING"]
            if bad or {e["id"] for e in found} != ids:
                print("only RUNNING entries of this queue can be resolved: " + ", ".join(bad + sorted(ids - {e['id'] for e in found})), file=sys.stderr)
                return 5
            shutil.copy2(path, f"{path}.before_qstale_{stamp}")
            for e in found:
                keep = ("run_id", "started_at", "worker_host")
                e.setdefault("interruptions", []).append({**{k: e.get(k) for k in keep}, "reason": reason, "at": stamp, "action": "held: not to be started again",
                                                          "result_file_present": bool(e.get("result_file")) and "{run_dir}" not in e["result_file"] and os.path.exists(e["result_file"])})
                e["status"], e["held_reason"] = "HELD", f"STALE: {reason}"
            tmp = path + ".qstale.tmp"
            with open(tmp, "w") as f:
                f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
                f.flush(); os.fsync(f.fileno())
            os.replace(tmp, path)
    print("held", sorted(ids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
