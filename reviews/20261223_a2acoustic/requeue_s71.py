#!/usr/bin/env python3
"""Repair the sec.71 queue entries on dgx1: replace command with the
corrected (brace-doubled) version from a regenerated entries file and
reset FAILED entries to PENDING under the queue lock.
usage: requeue_s71.py QUEUE.json ENTRIES.json
"""
import fcntl
import json
import sys

qpath, epath = sys.argv[1], sys.argv[2]
fixed = {e["id"]: e for e in json.load(open(epath))}
FAIL_KEYS = ("run_id", "finished_at", "result_sha256", "returncode", "raw_status",
             "taxonomy", "artifact_state", "error", "worker_host", "started_at",
             "verified", "verify_report", "killed", "source_identity_rc",
             "preflight_rc", "note", "dispatch_warning")
import os
qpath = os.path.realpath(qpath)
with open(qpath + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(qpath))
    touched = []
    for t in q:
        if t.get("id") in fixed:
            if t.get("status") not in ("FAILED", "PENDING"):
                sys.exit(f"refuse: {t['id']} status={t.get('status')}")
            t["command"] = fixed[t["id"]]["command"]
            t["status"] = "PENDING"
            for k in FAIL_KEYS:
                t.pop(k, None)
            touched.append(t["id"])
    missing = set(fixed) - set(touched)
    if missing:
        sys.exit(f"ids not in queue: {sorted(missing)}")
    tmp = qpath + ".qadd.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, qpath)
    print("requeued", touched)
