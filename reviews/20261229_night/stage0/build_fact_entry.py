#!/usr/bin/env python3
"""Build a factorial branch-z entry by cloning SA-N28-S0PAR-E0NONE.

Replaces the tf_freecap wrapper segment with factorial_branch_gen.py
+ diag dir, drops wrapper-only args, retargets manifest/out. Tail from
" > {run_dir}/gen.log" preserved byte-for-byte ({{ }} escapes intact).
usage (worker): build_fact_entry.py QUEUE ID MANIFEST OUT_EV DIAG OUT.json [FORK_PATH] [EXTRA_TOKENS_CSV]
"""
import copy
import json
import shlex
import sys

QUEUE, EID, MANIFEST, OUT_EV, DIAG, OUTJ = sys.argv[1:7]
FORK = sys.argv[7] if len(sys.argv) > 7 else "/home/gabriele/upb-runtime/staging-night28/factorial_branch_gen.py"
EXTRA = sys.argv[8].split(",") if len(sys.argv) > 8 and sys.argv[8] else []
q = json.load(open(QUEUE))
tpl = next(e for e in q if e["id"] == "SA-N28-S0PAR-E0NONE")
DROP = ("status", "started_at", "finished_at", "run_id", "result_sha256",
        "returncode", "raw_status", "taxonomy", "artifact_state", "verified",
        "verify_report", "worker_host", "dispatch_warning")
e = copy.deepcopy(tpl)
for k in DROP:
    e.pop(k, None)
e["id"] = EID
e["status"] = "PENDING"
e["timeout_s"] = 2700
e["hypothesis"] = ("factorial branch-z decomposition (FACTORIAL_D3_DESIGN): "
                   "per-frame cond/null/guided EOS logits on D3A3000-EMA")
cmd = e["command"]
head, sep, tail = cmd.partition(" > {run_dir}/gen.log")
assert sep and "{{" in tail
tokens = shlex.split(head)
assert tokens[2].endswith("tf_freecap.py"), tokens[2]
eval_path = tokens[3]
args = tokens[4:]
wrapper_val = {"--tf-out", "--items", "--stretch-kind", "--stretch-frames"}
wrapper_flag = {"--probe", "--free-capture"}
out_tokens, skip = [], False
for t in args:
    if skip:
        skip = False
        continue
    if t in wrapper_val:
        skip = True
        continue
    if t in wrapper_flag:
        continue
    out_tokens.append(t)
for i, t in enumerate(out_tokens):
    if t == "--out":
        out_tokens[i + 1] = OUT_EV
    if t == "--manifest":
        out_tokens[i + 1] = MANIFEST
new_head = " ".join([tokens[0], tokens[1], FORK, eval_path, DIAG] + out_tokens + EXTRA)
assert "tf_freecap" not in new_head
e["command"] = new_head + sep + tail
assert "{{" in e["command"]
json.dump([e], open(OUTJ, "w"), indent=1, ensure_ascii=False)
print("built", EID, "head:", new_head[:320])
