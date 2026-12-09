#!/usr/bin/env python3
"""Wave 2: four representations under one selected recipe on the larger pool (64K row exposures each), with and
without a held-out segment. usage: queue_wave2.py MACHINE(1|2) PEER_HOST HOLDOUT_SEGMENT LAST_W1_EVAL_ID..."""
import json
import os
import sys

TAG = os.environ.get("IDTAG", "")   # suffix for a re-queue after a failed gate; run directories are unchanged

machine, peer, holdout = sys.argv[1:4]
w1_evals = sys.argv[4:]
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
V2, RUNS = f"{R9}/v2", f"{R9}/runs"
ARMS = {"1": [("HYBRID", "hybrid_v3"), ("ATOMIC", "atomic_fixed")], "2": [("FLAT", "flat_v2"), ("SHUF", "hybrid_v3_shuffled")]}[machine]
common = {"pass_statuses": ["COMPLETE"], "timeout_s": 21600}
HTAG = os.environ.get("HTAG", "H")              # name tag of the held-out variant (H = ɡ, N = ɲ, ...)
ONLY_HOLDOUT = os.environ.get("ONLY_HOLDOUT") == "1"
out = [] if ONLY_HOLDOUT else [{
    "id": f"R9{TAG}-W1-SELECT", "status": "PENDING",
    "command": f"python3 {V2}/select_recipe.py {RUNS} {peer} {RUNS}/W1_SELECTION.json --wait-s 14400",
    "depends": w1_evals, "allow_dependency_status": ["PASS", "FAIL", "FAILED", "INCONCLUSIVE", "SKIPPED", "BLOCKED"],
    "pass_statuses": ["SELECTED", "SELECTED_PARTIAL", "FALLBACK"], "fail_statuses": [], "timeout_s": 18000,
    "result_file": f"{RUNS}/W1_SELECTION.json",
    "hypothesis": "Pre-registered rule (select_recipe.py docstring) picks the wave-2 recipe from wave-1 readouts.",
    "package": "select_recipe.py", "scientific_gate": "Selection for further training only; not a promotion.",
}]
for tag, hold in (((HTAG, holdout),) if ONLY_HOLDOUT else (("", ""), (HTAG, holdout))):
    for short, arm in ARMS:
        name = f"W2{tag}-{short}"
        extra = f" --holdout-segments {hold}" if hold else ""
        hyp = (f"Joint holdout of {hold} (no training row contains it; backbone AND encoder never see it in training). "
               "A compositional representation realises a segment whose features were all seen in other segments; "
               "the atomic and shuffled arms cannot. NOTE: the English parent already produces ɡ, so the ɡ variant "
               "tests access to an inherited sound through unseen feature composition, not acoustic acquisition; "
               "ɲ does not exist in the parent's language." if hold else
               "Seen-language quality of four representations with symmetric boundaries, prosody and unknown handling.")
        out.append({
            "id": f"R9{TAG}-{name}-TRAIN", "status": "PENDING",
            "command": f"bash {V2}/run_wave2_train.sh {name} {arm} 64000{extra}",
            "depends": [f"R9{TAG}-W1-SELECT"], "allow_dependency_status": ["PASS"], **common, "fail_statuses": ["FAILED"],
            "result_file": f"{RUNS}/{name}/train/results.json",
            "preflight": f"set -e; test ! -e {RUNS}/{name}/train/results.json; test -s {RUNS}/W1_SELECTION.json; "
                         f"test -s /home/gabriele/fable-upb-staging/data/r9pool7/pool_audit.json; bash -c 'cd {V2} && sha256sum -c SOURCES.sha256 --quiet'",
            "hypothesis": hyp, "package": "upbn/train.py (contract revision 2), data r9pool7",
            "scientific_gate": "Matched data, exposure, recipe and seed across arms; read from free-running evaluations.",
        })
        for when, weights, opts in (("half", "raw", "--per-language 12"), ("final", "raw", "--lang-mode true --lang-mode null"),
                                    ("final", "ema", "")):
            env = f"FOCUS={hold} " if hold else ""
            out.append({
                "id": f"R9{TAG}-{name}-EVAL-{when.upper()}-{weights.upper()}", "status": "PENDING",
                "command": f"{env}bash {V2}/run_wave2_eval.sh {name} {when} {weights} {opts}".strip(),
                "depends": [f"R9{TAG}-{name}-TRAIN"], "allow_dependency_status": ["PASS"], **common,
                "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"], "timeout_s": 7200,
                "result_file": f"{RUNS}/{name}/eval_{when}_{weights}/results.json",
                "hypothesis": hyp, "package": "eval_upb_native.py (v2) + score_recognition.py",
                "scientific_gate": "Calibrated languages only; held-out segment recall only where the recogniser's "
                                   "real-speech target rate passes.",
            })
print(json.dumps(out))
