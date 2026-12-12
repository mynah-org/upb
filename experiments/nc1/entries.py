#!/usr/bin/env python3
"""Queue entries of cycle NC1 (JSON on stdout; add with experiments/r9/qadd.py). Ids start with SA- (budget guard).
usage: entries.py SPEC.json        SPEC: [{"id": "A-TRAIN", "step": "train", "args": [...], "depends": ["..."], "gpu_h": 0.35, "timeout_s": 5400}, ...]
`depends` names ids of the same spec (prefixed here) or full ids of entries already in the queue (starting with SA-)."""
import json
import os
import shlex
import sys

run = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.sh")
spec = json.load(open(sys.argv[1], encoding="utf-8"))
tag = spec["tag"]
out = []
for s in spec["entries"]:
    env = "".join(f"{k}={shlex.quote(str(v))} " for k, v in (s.get("env") or {}).items())     # e.g. {"UPB_GATE_STAGE": "R6P"}
    e = {"id": f"SA-{tag}-{s['id']}", "command": env + (f"UPB_STAGE_ESTIMATE_H={s['gpu_h']} " if s.get("gpu_h") else "") + f"bash {run} {s['step']} {{run_dir}}/results.json " + " ".join(shlex.quote(str(a)) for a in s["args"]),
         "result_file": "{run_dir}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": s.get("timeout_s", 5400), "status": "PENDING",
         "hypothesis": s.get("hypothesis", spec.get("hypothesis", ""))}
    if s.get("depends"):
        e["depends"] = [d if d.startswith("SA-") else f"SA-{tag}-{d}" for d in s["depends"]]
        e["allow_dependency_status"] = ["PASS"]
    out.append(e)
print(json.dumps(out, indent=1, ensure_ascii=False))
