#!/usr/bin/env python3
"""Append U7S2-eval, CMERGE-gen, CMERGE-readout to the DGX2 main-lane queue (atomic tmp + os.replace; no other entry
touched). Refuses if any id already exists. usage: append_entries.py QUEUE.json"""
import json, os, sys
q_p = sys.argv[1]
S = "/home/gabriele/fable-upb-staging/regression"
E = [
    {"id": "U7S2-eval", "status": "PENDING", "command": f"bash {S}/u7_redundancy/u7s2_eval.sh {{run_dir}}",
     "depends": ["U7-S-train-a", "U7-S-train-b", "U7-S-train-c", "U7-S-train-d"], "allow_dependency_status": ["PASS"],
     "pass_statuses": ["COMPLETE"], "fail_statuses": [], "timeout_s": 14400, "result_file": "{run_dir}/results.json",
     "package": "fable-upb-staging/regression/u7_redundancy",
     "hypothesis": "U7S2 (PREREG_U7S2.md): standalone decision instrument for U7 full training. Frozen 1500-step sentinel "
                   "checkpoints a b c (+ d) + base on a FRESH Kabyle panel (u7s2_items.json: 69 marked-q units + 46 plain-only k units, "
                   "one item per speaker, speakers disjoint from every arm and from eval_items.json), seeds 11 12, token ids kept, "
                   "paired stratified cluster bootstrap, all-item missing-as-failure sensitivity. GO = every core arm delta d >= .15 "
                   "with lower 95% > 0 and FA rise <= .15 (one-sided upper FA bound reported). A GO is reported only: it does NOT "
                   "unlock or modify U7-F-*; the original U7S NO_GO stays; A150 is exploratory. Outputs out/U7S2.{txt,json}."},
    {"id": "CMERGE-gen", "status": "PENDING", "command": f"bash {S}/cumulative3/cmerge_jobs.sh gen {{run_dir}}",
     "depends": [], "allow_dependency_status": ["PASS"], "pass_statuses": ["COMPLETE"], "fail_statuses": [], "timeout_s": 10800,
     "result_file": "{run_dir}/results.json", "package": "fable-upb-staging/regression/cumulative3",
     "hypothesis": "C-MERGE (PREREG_CMERGE.md), label RESEARCH_ONLY_EOS_LIMITED, research lineage only (never a CUM3 / production "
                   "input). Audited additive merge of the base-relative deltas B11 lora4000 (Tamil, PX) + KC t4000 (Kabyle, PX) on "
                   "Mixed23 (parent sha chain, layout, overlapping table rows summed and logged, merge order parity bitwise); "
                   "generation parity of base and each single delta vs the PX wavs; merged-model generation on the PX items "
                   "(1,686 x seeds 11 12) + recognition. GPU ~1 h."},
    {"id": "CMERGE-readout", "status": "PENDING", "command": f"bash {S}/cumulative3/cmerge_jobs.sh readout {{run_dir}} CMERGE-gen",
     "depends": ["CMERGE-gen"], "allow_dependency_status": ["PASS"], "pass_statuses": ["COMPLETE"], "fail_statuses": ["NO_GO"],
     "timeout_s": 21600, "result_file": "{run_dir}/results.json", "package": "fable-upb-staging/regression/cumulative3",
     "hypothesis": "C-MERGE readout (CPU): combine with PX base / single-donor outputs, frozen preserve gate, STIT, Tamil ssl_probe_v2 "
                   "+ Kabyle probe_L12_neutral with per-token export, adapt_gate information only. Decision: each prior contrast "
                   "(ta ɻ ɖ ʈ ɭ vs ta_orig; kab q|k ħ|h zˤ|z ðˤ|ð vs kab_orig) delta d lower 95% >= -.10 and FA rise upper 95% <= .10; "
                   "missing-as-failure bounds reported. Outputs out_cmerge/CMERGE.{txt,json}. RESEARCH_ONLY_EOS_LIMITED."},
]
q = json.load(open(q_p))
ids = {e["id"] for e in q}
assert not ids & {e["id"] for e in E}, f"ids exist: {ids & {e['id'] for e in E}}"
n0 = len(q)
q2 = q + E
tmp = q_p + ".tmp_append_u7s2_cmerge"
with open(tmp, "w") as f:
    f.write(json.dumps(q2, ensure_ascii=False, indent=2) + "\n")
json.load(open(tmp))
os.replace(tmp, q_p)
q3 = json.load(open(q_p))
assert len(q3) == n0 + 3 and q3[:n0] == q, "queue changed concurrently"
print("appended", [e["id"] for e in E], "queue length", len(q3))
