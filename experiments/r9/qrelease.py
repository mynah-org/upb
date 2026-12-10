#!/usr/bin/env python3
"""Release entries held for a named reason, only against a passing release-gate file (worker lock convention).
The gate file is the output of v3/audit_ledger.py gate; it must report status COMPLETE for the named stage and carry
the sha256 of the ledger given here. Nothing else turns such a hold into PENDING (qretry.py refuses HELD).
usage: qrelease.py QUEUE.json GATE.json STAGE LEDGER.json HELD_REASON_PREFIX ID [ID...]"""
import fcntl
import hashlib
import json
import os
import sys

path, gate_path, stage, ledger_path, reason = sys.argv[1:6]
ids = set(sys.argv[6:])
gate = json.load(open(gate_path))
ledger_sha = hashlib.sha256(open(ledger_path, "rb").read()).hexdigest()
if gate.get("status") != "COMPLETE" or gate.get("stage") != stage or not gate.get("evidence_checked"):
    sys.exit(f"release gate {gate_path}: status {gate.get('status')} stage {gate.get('stage')} evidence_checked {gate.get('evidence_checked')}: nothing released")
if gate.get("ledger_sha256") != ledger_sha:
    sys.exit("the release gate was computed on another ledger: nothing released")
with open(path + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(path))
    done = []
    for e in q:
        if e["id"] in ids:
            if e["status"] != "HELD" or not str(e.get("held_reason", "")).startswith(reason):
                sys.exit(f"{e['id']} is {e['status']} ({e.get('held_reason')}): not a hold of this kind, nothing released")
            done.append(e)
    if {e["id"] for e in done} != ids:
        sys.exit(f"unknown ids {sorted(ids - {e['id'] for e in done})}")
    for e in done:
        e.setdefault("releases", []).append({"held_reason": e.pop("held_reason"), "gate": {k: gate.get(k) for k in ("stage", "generated_at", "ledger_sha256")}})
        e["status"] = "PENDING"
    tmp = path + ".qrelease.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    print("released", sorted(ids))
