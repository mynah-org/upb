#!/usr/bin/env python3
"""Build SA-N28-S0PAR-EPLAIN: plain evaluator run cloned from FREECAP-PT.

Same checkpoint/manifest/seed/cfg/weights/limits as E0NONE, but invoked
directly on the pinned evaluator (no tf_freecap wrapper, no hooks), for
the 3-way S0 parity identity (uninstalled vs disarmed vs armed).
usage (worker): build_eplain.py QUEUE.json OUT.json
"""
import copy
import json
import shlex
import sys

q = json.load(open(sys.argv[1]))
tpl = next(e for e in q if e["id"] == "SA-E1-DGX-FREECAP-PT")
DROP = ("status", "started_at", "finished_at", "run_id", "result_sha256", "returncode",
        "raw_status", "taxonomy", "artifact_state", "verified", "verify_report",
        "worker_host", "blocked_origin", "blocked_at", "blocked_kind", "blocked_by",
        "blocked_reason", "block_history", "depends", "expect", "gpu_h")
e = copy.deepcopy(tpl)
for k in DROP:
    e.pop(k, None)
e["id"] = "SA-N28-S0PAR-EPLAIN2"
e["status"] = "PENDING"
e["timeout_s"] = 1800
e["hypothesis"] = "S0 parity gate (iii)/(i): uninstalled plain evaluator baseline, same args as E0NONE"
cmd = e["command"].split(" > {run_dir}/gen.log")[0]
tokens = shlex.split(cmd)
# tokens: [HF_HOME=..., python, tf_freecap.py, eval_path, args...]
assert tokens[2].endswith("tf_freecap.py"), tokens[2]
eval_path = tokens[3]
args = tokens[4:]
wrapper_val = {"--tf-out", "--items", "--stretch-kind", "--stretch-frames"}
wrapper_flag = {"--probe", "--free-capture", "--attn", "--attn-out"}
out_tokens, skip = [], False
for t in args:
    if skip:
        skip = False
        continue
    if t in wrapper_val:
        skip = True
        continue
    if t in wrapper_flag:
        if t in ("--attn-out",):
            skip = True
        continue
    out_tokens.append(t)
# retarget --out
for i, t in enumerate(out_tokens):
    if t == "--out":
        out_tokens[i + 1] = "/home/gabriele/upb-runtime/exp/nc1/N28S0/eplain2/ev"
new_tokens = [tokens[0], tokens[1], eval_path] + out_tokens
assert all(" " not in t and "\t" not in t for t in new_tokens), new_tokens
# Plain join: $HOME tokens must stay unquoted so the queue shell expands
# them (single-quoting was the EPLAIN v1 WORKER_EXCEPTION cause).
e["command"] = " ".join(new_tokens) + " > {run_dir}/gen.log 2>&1; rc=$?; " \
    "python3 -c 'import json,sys; r=int(sys.argv[2]); " \
    "json.dump({\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}," \
    "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json; exit $rc"
print(e["command"][:1500])
json.dump([e], open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print("wrote", sys.argv[2])
