#!/usr/bin/env python3
"""Append to EXPERIMENTS.jsonl every finished queue entry of both workers that the ledger does not hold yet.
Source of truth: the persistent queue files (read over ssh, text only). Interpretation stays in NEXT.md: the ledger
records identity, command, hypothesis, times, return code and the result hash. usage: sync_ledger.py [--dry]"""
import json, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; LED = HERE / "EXPERIMENTS.jsonl"
Q = {"dgx1": ("dgx", "persistent_dgx1.json"), "dgx2": ("dgx2", "persistent_dgx2.json")}
have = set()
for l in LED.read_text().splitlines():
    try: have.add(json.loads(l).get("run_id"))
    except Exception: pass
new = []
for worker, (host, name) in Q.items():
    raw = subprocess.run(["ssh", host, f"cat ~/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/{name}"], capture_output=True, text=True, check=True).stdout
    q = json.loads(raw); jobs = q["jobs"] if isinstance(q, dict) else q
    for j in jobs:
        rid = j.get("run_id")
        if not rid or rid in have or j.get("status") in ("PENDING", "RUNNING"): continue
        new.append({"id": j["id"], "status": j["status"], "worker": worker, "run_id": rid, "started_at": j.get("started_at"), "finished_at": j.get("finished_at"), "returncode": j.get("returncode"),
                    "artifact": "results.json", "artifact_sha256": j.get("result_sha256"), "command": j.get("command"), "hypothesis": j.get("hypothesis"),
                    "interpretation": "see NEXT.md (dated entry for this id); queue status is execution status, not a scientific verdict", "ledger_source": "sync_ledger.py"})
new.sort(key=lambda e: e.get("started_at") or "")
print(len(new), "new entries;", "first", new[0]["id"] if new else None, "last", new[-1]["id"] if new else None)
if "--dry" not in sys.argv and new:
    with open(LED, "a") as f:
        for e in new: f.write(json.dumps(e, ensure_ascii=False) + "\n")
