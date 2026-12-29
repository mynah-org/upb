#!/usr/bin/env python3
"""Release entries held for a named reason, only against a passing release-gate file (worker lock convention).
The gate file is the output of v3/audit_ledger.py gate; it must report status COMPLETE for the named stage and carry
the sha256 of the ledger given here. Nothing else turns such a hold into PENDING (qretry.py refuses HELD).
An entry is released only if its hold reason is exactly "<HELD_REASON_PREFIX>: release only through the audit-ledger
gate (<STAGE>)", and, for a training entry, if its own preflight recomputes that stage's gate.
usage: qrelease.py QUEUE.json GATE.json STAGE LEDGER.json HELD_REASON_PREFIX ID [ID...]"""
import fcntl
import hashlib
import json
import os
import sys

path, gate_path, stage, ledger_path, reason = sys.argv[1:6]
ids = set(sys.argv[6:])
path = os.path.realpath(path)          # one lock file per queue, whatever spelling of the path is given (the worker resolves it too)
gate = json.load(open(gate_path))
ledger_sha = hashlib.sha256(open(ledger_path, "rb").read()).hexdigest()
if gate.get("status") != "COMPLETE" or gate.get("stage") != stage or not gate.get("evidence_checked"):
    sys.exit(f"release gate {gate_path}: status {gate.get('status')} stage {gate.get('stage')} evidence_checked {gate.get('evidence_checked')}: nothing released")
if gate.get("ledger_sha256") != ledger_sha:
    sys.exit("the release gate was computed on another ledger: nothing released")
# A gate file is evidence of the moment it was computed (the evidence on disk can change afterwards): it releases only
# while it is fresh. The gate job computes it and calls this tool in the same command; a hand-made later call with an old
# file releases nothing (second-round review: an entry held again must not be released by yesterday's gate).
import datetime as _dt
try:
    _age = (_dt.datetime.now(_dt.timezone.utc) - _dt.datetime.strptime(gate["generated_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)).total_seconds()
except Exception:
    sys.exit("the release gate carries no readable generation time: nothing released")
if not -60 <= _age <= 600:
    sys.exit(f"the release gate was computed {_age:.0f} s ago (limit 600): compute it again; nothing released")
with open(path + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(path))
    done, already = [], []
    expected = f"{reason}: release only through the audit-ledger gate ({stage})"
    for e in q:
        if not isinstance(e, dict) or not isinstance(e.get("id"), str):
            continue                                # a malformed item is the worker's to quarantine; it is never edited here
        if e["id"] in ids:
            # the hold must name THIS stage's gate exactly (a SERIAL hold, or a hold for another stage, is not released
            # by a passing gate of this one), and a training entry must itself carry this stage's gate in its preflight
            last = (e.get("releases") or [{}])[-1]
            if e["status"] != "HELD" and last.get("held_reason") == expected and (last.get("gate") or {}).get("ledger_sha256") == ledger_sha:
                already.append(e["id"]); continue      # released by an earlier run of this gate on this ledger (a gate job repeated after an interruption)
            if e["status"] != "HELD" or e.get("held_reason") != expected:
                sys.exit(f"{e['id']} is {e['status']} ({e.get('held_reason')}): not a hold for the gate of {stage}, nothing released")
            pre = e.get("preflight", "")
            if "run_acq3_train.sh" in e.get("command", "") and not ("audit_ledger.py gate" in pre and f" {stage} " in pre):
                sys.exit(f"{e['id']}: a training entry without the gate of {stage} in its preflight, nothing released")
            done.append(e)
    if {e["id"] for e in done} | set(already) != ids:
        sys.exit(f"unknown ids {sorted(ids - {e['id'] for e in done} - set(already))}")
    for e in done:
        e.setdefault("releases", []).append({"held_reason": e.pop("held_reason"), "gate": {k: gate.get(k) for k in ("stage", "generated_at", "ledger_sha256")}})
        e["status"] = "PENDING"
    tmp = path + ".qrelease.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    print("released", sorted(e["id"] for e in done), "already released by this gate", sorted(already))
