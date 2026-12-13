#!/usr/bin/env python3
"""Queue entries of cycle NC1 (JSON on stdout; add with experiments/r9/qadd.py). Ids start with SA- (budget guard).
usage: entries.py SPEC.json        SPEC: [{"id": "A-TRAIN", "step": "train", "args": [...], "depends": ["..."], "gpu_h": 0.35, "timeout_s": 5400}, ...]
`depends` names ids of the same spec (prefixed here) or full ids of entries already in the queue (starting with SA-)."""
import json
import os
import re
import shlex
import sys

run = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.sh")
spec = json.load(open(sys.argv[1], encoding="utf-8"))
tag = spec["tag"]
out = []
for s in spec["entries"]:
    envd = s.get("env") or {}                                 # e.g. {"UPB_GATE_STAGE": "R6P"}
    bad = [k for k in envd if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)]
    if bad or ("UPB_STAGE_ESTIMATE_H" in envd and s.get("gpu_h") is not None):
        raise SystemExit(f"entry {s['id']}: invalid environment names {bad} or the stage estimate given twice")
    env = "".join(f"{k}={shlex.quote(str(v))} " for k, v in envd.items())
    est = f"UPB_STAGE_ESTIMATE_H={shlex.quote(str(s['gpu_h']))} " if s.get("gpu_h") is not None else ""      # 0 is an estimate too
    args = [os.path.expanduser("~") + a[5:] if isinstance(a, str) and a.startswith("$HOME/") else str(a) for a in s["args"]]     # the specifications kept in the repository write $HOME
    if any("$" in a for a in args):
        raise SystemExit(f"entry {s['id']}: an argument still holds an unexpanded variable: {[a for a in args if '$' in a]}")
    e = {"id": f"SA-{tag}-{s['id']}", "command": env + est + f"bash {shlex.quote(run)} {shlex.quote(str(s['step']))} {{run_dir}}/results.json " + " ".join(shlex.quote(a) for a in args),
         "result_file": "{run_dir}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": s.get("timeout_s", 5400), "status": "PENDING",
         "hypothesis": s.get("hypothesis", spec.get("hypothesis", ""))}
    if s.get("depends"):
        e["depends"] = [d if d.startswith("SA-") else f"SA-{tag}-{d}" for d in s["depends"]]
        e["allow_dependency_status"] = ["PASS"]
    out.append(e)
print(json.dumps(out, indent=1, ensure_ascii=False))
