"""Queue surgery for the Georgian dose screens (2026-12-26 recovery).

1. Backup the queue file beside itself with a stamp.
2. In KAEG-* and KAEGFS0-* generation entries only, replace the panel
   manifest ka_dev.jsonl (prompt == target recording, rejected by the
   exposure contract) with ka_panel.jsonl (prompt from another
   utterance of the same pseudo-speaker).
Runs under the queue flock with atomic replace (qadd convention).
Prints the allow_dependency_status of KAEG-PARENT for inspection.

usage: ka_queue_surgery.py QUEUE_JSON
"""
import fcntl
import json
import os
import shutil
import sys
import time

PATH = os.path.realpath(sys.argv[1])
OLD = "/home/gabriele/upb-runtime/staging-ka1/ka_dev.jsonl"
NEW = "/home/gabriele/upb-runtime/staging-ka1/ka_panel.jsonl"
PREFIXES = ("SA-E1-DGX-KAEG-", "SA-E1-DGX-KAEGFS0-")

stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
backup = PATH + ".bak-" + stamp
shutil.copy2(PATH, backup)
print("backup", backup)

with open(PATH + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(PATH))
    changed = []
    for e in q:
        if not isinstance(e, dict) or not isinstance(e.get("id"), str):
            continue
        if e["id"].startswith(PREFIXES) and OLD in str(e.get("command", "")):
            e["command"] = e["command"].replace(OLD, NEW)
            e.setdefault("command_history", []).append({
                "at": stamp, "change": "panel ka_dev.jsonl -> ka_panel.jsonl",
                "reason": "prompt_is_target_recording CONTRACT_VIOLATION on KAEGFS0 (2026-12-26); panel rebuilt with prompt from a different utterance of the same pseudo-speaker"})
            changed.append(e["id"])
        if e["id"] == "SA-E1-DGX-KAEG-PARENT":
            print("KAEG-PARENT allow_dependency_status =",
                  e.get("allow_dependency_status"), "depends =", e.get("depends"))
    tmp = PATH + ".surgery.tmp"
    with open(tmp, "w") as f:
        json.dump(q, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, PATH)
print("changed", changed)
