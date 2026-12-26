#!/usr/bin/env python3
"""Fix PLAST queue entries after the ANCHOR28/r7 ledger-gate refusal.

The 2026-12-17 SEQDEES clones pinned UPB_GATE_STAGE=ANCHOR28 (trainer
revision r7); the current checkout's upbn files no longer equal the r7
pinned list, so upb_guard_gate refused all six PLAST trainings in <1 min
each (FAILED, readouts BLOCKED on dependency). Retarget the six TRAIN
entries to the currently registered stage VELDIST8 (the stage under which
KAEJ2AR2 trained PASS on 2026-12-26) and reset TRAIN/GEN/SCORE statuses to
PENDING with run-state fields stripped. Cross-revision note: SEQDEESR
reference trained under r7; PLAST arms train under the VELDIST8 revision —
arm-vs-arm comparison unaffected, L4 vs SEQDEESR crosses revisions
(recorded in NIGHT_NOTES). Queue backup written before atomic replace.
"""
import json
import os
import shutil
import sys
import time

QPATH = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/upb-runtime/queues/standalone.json")

STATE_FIELDS = ["started_at", "finished_at", "run_id", "result_sha256",
                "returncode", "raw_status", "taxonomy", "artifact_state",
                "verified", "verify_report", "worker_host", "blocked_at",
                "blocked_by", "blocked_kind", "blocked_origin",
                "blocked_reason"]


def main():
    q = json.load(open(QPATH))
    n_gate = n_reset = 0
    for e in q:
        i = e.get("id", "")
        if not i.startswith("SA-E1-DGX-PLAST-"):
            continue
        if i.endswith("-TRAIN"):
            assert "UPB_GATE_STAGE=ANCHOR28" in e["command"], i
            e["command"] = e["command"].replace(
                "UPB_GATE_STAGE=ANCHOR28", "UPB_GATE_STAGE=VELDIST8")
            n_gate += 1
        if e.get("status") in ("FAILED", "BLOCKED"):
            e["status"] = "PENDING"
            for f in STATE_FIELDS:
                e.pop(f, None)
            n_reset += 1
    assert n_gate == 6, n_gate
    bak = QPATH + ".bak-plastgate-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    shutil.copy(QPATH, bak)
    tmp = QPATH + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(q, fh, indent=1)
    os.replace(tmp, QPATH)
    print("gate retargeted", n_gate, "reset", n_reset, "backup", bak)


if __name__ == "__main__":
    main()
