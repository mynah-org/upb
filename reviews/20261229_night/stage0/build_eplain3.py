#!/usr/bin/env python3
"""Build SA-N28-S0PAR-EPLAIN3 by cloning E0NONE verbatim.

Head tokens are filtered (wrapper binary + wrapper-only args removed);
the tail from " > {run_dir}/gen.log" onward is preserved byte-for-byte
(it contains the {{ }} escapes the queue interpolator requires).
usage (worker): build_eplain3.py QUEUE.json OUT.json
"""
import copy
import json
import shlex
import sys

q = json.load(open(sys.argv[1]))
tpl = next(e for e in q if e["id"] == "SA-N28-S0PAR-E0NONE")
DROP = ("status", "started_at", "finished_at", "run_id", "result_sha256",
        "returncode", "raw_status", "taxonomy", "artifact_state", "verified",
        "verify_report", "worker_host", "dispatch_warning")
e = copy.deepcopy(tpl)
for k in DROP:
    e.pop(k, None)
e["id"] = "SA-N28-S0PAR-EPLAIN3"
e["status"] = "PENDING"
e["timeout_s"] = 1800
e["hypothesis"] = ("S0 parity gate (i): uninstalled plain evaluator baseline "
                   "cloned verbatim from E0NONE (wrapper segment removed, "
                   "tail byte-identical)")
cmd = e["command"]
head, sep, tail = cmd.partition(" > {run_dir}/gen.log")
assert sep and "{{" in tail
tokens = shlex.split(head)
# tokens: [HF_HOME=..., python, tf_freecap.py, eval_path, args...]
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
        out_tokens[i + 1] = "/home/gabriele/upb-runtime/exp/nc1/N28S0/eplain3/ev"
new_head = " ".join([tokens[0], tokens[1], eval_path] + out_tokens)
assert "tf_freecap" not in new_head and " " not in eval_path
e["command"] = new_head + sep + tail
assert "{{" in e["command"] and "tf_freecap" not in e["command"]
json.dump([e], open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print("built EPLAIN3 head:", new_head[:300])
