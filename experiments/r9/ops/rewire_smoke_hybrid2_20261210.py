#!/usr/bin/env python3
"""Once R9d-ACQ3-SMOKE-HYBRID has left RUNNING: if it FAILED (retries exhausted), add the same smoke as a new entry
(tag HYBRID2, corrected check) right after it and point the entries that depended on it to the new one. The failed
entry and its history stay as they are. Worker lock convention (flock on <queue>.lock, atomic replace)."""
import copy, fcntl, json, os, sys, time
# RECORD ONLY. Ran once on 2026-12-10 and exited without writing (the smoke passed). Both reviews found defects in it
# (a third run directory not renamed, BLOCKED dependents not reset, non-durable write): it must not be reused.
sys.exit("rewire_smoke_hybrid2_20261210.py is kept as a record and must not be run")
path = sys.argv[1]; OLD, NEW = "R9d-ACQ3-SMOKE-HYBRID", "R9d-ACQ3-SMOKE-HYBRID2"
while True:
    st = next(e["status"] for e in json.load(open(path)) if e["id"] == OLD)
    if st not in ("RUNNING", "PENDING"):
        break
    time.sleep(30)
print("smoke status", st)
if st == "PASS":
    sys.exit(0)
with open(path + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(path))
    if any(e["id"] == NEW for e in q):
        sys.exit("already added")
    i = next(k for k, e in enumerate(q) if e["id"] == OLD)
    src = q[i]
    new = {k: copy.deepcopy(src[k]) for k in ("command", "depends", "allow_dependency_status", "pass_statuses", "fail_statuses", "timeout_s", "result_file", "preflight", "hypothesis")}
    for k in ("command", "result_file", "preflight"):
        new[k] = new[k].replace("run_acq3_smoke.sh HYBRID ", "run_acq3_smoke.sh HYBRID2 ").replace("ACQ3-SMOKE-HYBRIDA", "ACQ3-SMOKE-HYBRID2A").replace("ACQ3-SMOKE-HYBRIDB", "ACQ3-SMOKE-HYBRID2B")
    new.update({"id": NEW, "status": "PENDING"})
    new["hypothesis"] += " Re-issue of R9d-ACQ3-SMOKE-HYBRID (three FAILED verdicts kept there: trainer defect fixed, then two defects of the check) with the completed revision-2 resume criterion."
    q.insert(i + 1, new)
    for e in q:
        if e["id"] != NEW and OLD in e.get("depends", []) and e["status"] in ("PENDING", "HELD", "BLOCKED"):
            e.setdefault("depends_history", []).append({"was": list(e["depends"]), "reason": f"{OLD} re-issued as {NEW}"})
            e["depends"] = [NEW if d == OLD else d for d in e["depends"]]
            print("rewired", e["id"], e["status"])
    tmp = path + ".tmp"
    json.dump(q, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, path)
print("added", NEW)
