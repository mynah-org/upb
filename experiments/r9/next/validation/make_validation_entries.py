#!/usr/bin/env python3
"""Queue entries of the GPU validation smokes (worker 1 lane), all HELD: nothing runs until the owner releases them
tonight, after the CPU validation has passed. Each entry goes through the budget guard (ceiling 60 GPU-hours, the
campaign prefix R10) and writes only under the gap-cycle staging directory. Estimated 0.1 h (reference, dump), 0.25 h (three parity runs), 0.4 h (five interventions).
usage: make_validation_entries.py OUT.json"""
import json
import sys

STAGE = "/home/gabriele/fable-upb-staging"
R9, G = f"{STAGE}/regression/upb_native_r9", f"{STAGE}/gap_cycle_20261211"
Q = "/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json"
PEER = f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json"
HYP = ("Gap-cycle validation (2026-12-11), not an experiment: {what} Code under test is the staged copy in gap_cycle_20261211; the pinned "
       "evaluator and the checkpoint are only read.")


def entry(step, what, deps, base=""):
    out = f"{G}/runs/V-{step.upper()}"
    est = {"base": 0.1, "parity": 0.25, "causal": 0.55, "eosdump": 0.1}[step]
    guard = f"python3 {R9}/v3/budget_guard.py {G}/runs/budget_V-{step.upper()}.json 60 {est} R10 {Q} {PEER} > /dev/null && "
    return {"id": f"R10v-GAP-{step.upper()}", "status": "HELD", "depends": deps, "allow_dependency_status": ["PASS"], "timeout_s": 5400,
            "result_file": f"{out}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED", "CONTRACT_VIOLATION"],
            "preflight": f"set -e; test -s {G}/runs/CPU/SUMMARY.json; grep -q '\"status\": \"COMPLETE\"' {G}/runs/CPU/SUMMARY.json; test ! -e {out}",
            "command": guard + f"bash {G}/experiments/r9/next/validation/run_validation_gpu.sh {step} {out} {base}".rstrip(), "hypothesis": HYP.format(what=what)}


def entries():
    b = f"{G}/runs/V-BASE"
    return [entry("base", "reference generation of 8 held-out-panel rows by the pinned evaluator alone.", []),
            entry("parity", "a null intervention and two executed identity interventions through the launcher must each reproduce the reference bit for bit.", ["R10v-GAP-BASE"], b),
            entry("causal", "five interventions on zˤ over 4 rows with and 4 without the segment: untouched recordings bit-identical, touched ones changed.", ["R10v-GAP-PARITY"], b),
            entry("eosdump", "the head-silenced trajectory dump must contain the served traces and replay to the served stops.", ["R10v-GAP-BASE"], b)]


if __name__ == "__main__":
    json.dump(entries(), open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
    print(len(entries()), "entries (all HELD)")
