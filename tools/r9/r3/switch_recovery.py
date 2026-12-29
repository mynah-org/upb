#!/usr/bin/env python3
"""Point the PENDING recovery readouts of a lane at the resumable runner (r3) and append the guidance sweep.
Only entries that have not started are changed; the previous command is kept in `command_before_r3`.
usage: switch_recovery.py QUEUE.json LANE ARM EVALUATOR_SHA16"""
import fcntl
import json
import os
import sys

path, lane, arm, sha = sys.argv[1:5]
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
with open(path + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(path))
    changed = []
    for e in q:
        if e["id"].startswith("R9-RECOVER-") and e["status"] == "PENDING" and f"{R9}/run_eval.sh" in e["command"]:
            e["command_before_r3"] = e["command"]
            e["command"] = e["command"].replace(f"{R9}/run_eval.sh", f"{R9}/r3/run_eval.sh")
            e["preflight"] = f'set -e; test "$(sha256sum {R9}/r3/eval_upb_native.py | cut -c1-16)" = {sha}'
            e["package"] = "r3/eval_upb_native.py (upb-native-eval/2, journalled resume, lane yield) + score_recognition.py"
            changed.append(e["id"])
    sweep = f"R9-CFGSWEEP-{arm}"
    if sweep not in {e["id"] for e in q}:
        deps = [e["id"] for e in q if e["id"].startswith(f"R9-RECOVER-{arm}-")]
        q.append({"id": sweep, "status": "PENDING",
                  "command": f"bash {R9}/r3/run_cfg_sweep.sh {{run_dir}} {arm} {lane}", "depends": deps,
                  "allow_dependency_status": ["PASS", "FAIL", "FAILED", "INCONCLUSIVE"],
                  "pass_statuses": ["COMPLETE"], "fail_statuses": [], "timeout_s": 28800,
                  "result_file": "{run_dir}/results.json",
                  "hypothesis": "The guidance optimum of the recovered checkpoints lies between cfg 1 and 2 and may move with training steps.",
                  "package": "r3/run_cfg_sweep.sh (selection rule fixed in the script) + r3/eval_upb_native.py",
                  "scientific_gate": "Descriptive: cfg 1.25 / 1.5 / 1.75 on the best and the latest checkpoint, read against the cfg 1 / cfg 2 series of all recovered checkpoints; no trend claim from fewer than four milestones."})
        changed.append(sweep)
    tmp = path + ".switch.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)
    print("changed", changed)
