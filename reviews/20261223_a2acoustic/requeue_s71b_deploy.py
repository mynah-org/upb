#!/usr/bin/env python3
"""After deploying staged tf_eos (sha f817653e) to the deployed tree on
dgx1: repoint the four FAILED sec.71b entries from the staging copy to
$HOME/upb/experiments/r9/next/tf_eos.py (sibling eos_replay.py import)
and reset them to PENDING under the queue lock.
usage: requeue_s71b_deploy.py QUEUE.json
"""
import fcntl
import json
import os
import sys

qpath = os.path.realpath(sys.argv[1])
OLD = "$HOME/upb-runtime/staging/tf_eos_71b.py"
NEW = "$HOME/upb/experiments/r9/next/tf_eos.py"
FAIL_KEYS = ("run_id", "finished_at", "result_sha256", "returncode", "raw_status",
             "taxonomy", "artifact_state", "error", "worker_host", "started_at",
             "verified", "verify_report", "killed", "source_identity_rc",
             "preflight_rc", "note", "dispatch_warning")
with open(qpath + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(qpath))
    touched = []
    for t in q:
        if "TFEOS-S71B" in str(t.get("id", "")):
            if t.get("status") not in ("FAILED", "PENDING"):
                sys.exit(f"refuse: {t['id']} status={t.get('status')}")
            if OLD in t["command"]:
                t["command"] = t["command"].replace(OLD, NEW)
            t["status"] = "PENDING"
            for k in FAIL_KEYS:
                t.pop(k, None)
            touched.append(t["id"])
    if len(touched) != 4:
        sys.exit(f"expected 4 sec.71b entries, found {touched}")
    tmp = qpath + ".qadd.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, qpath)
    print("requeued", touched)
