#!/usr/bin/env python3
"""Queue entries for the power follow-up (PX-*) and the TAE chain repair (TAE2-fit). Writes entries_px.json."""
import json
S = "/home/gabriele/fable-upb-staging"; J = f"bash {S}/regression/power_x/px_jobs.sh"
ANY = ["PASS", "FAIL", "INCONCLUSIVE", "FAILED", "SKIPPED", "COMPLETE"]
LIM = (" Frozen gate rule sha dd3d752c and thresholds unchanged; pre-registration regression/power_x/PREREG_20261204.md. "
       "Limitations kept: leakage_evaluator_uncalibrated, contrast_original_languages_not_measured, probes validated on "
       "Kabyle / Tamil speech only, no listening.")
E = []
def e(i, cmd, dep, allow, t, ps, fs, pkg, hyp):
    x = {"id": i, "status": "PENDING", "command": cmd, "depends": dep, "timeout_s": t, "result_file": "{run_dir}/results.json",
         "pass_statuses": ps, "fail_statuses": fs, "package": pkg, "hypothesis": hyp + LIM}
    if allow is not None: x["allow_dependency_status"] = allow
    E.append(x)
GEN = (["PARTIAL", "COMPLETE", "PASS"], ["PREFLIGHT_FAILED"])
CPLT = (["COMPLETE"], ["PREFLIGHT_FAILED", "FAILED", "INCOMPLETE"])
e("TAE2-fit", f"bash {S}/regression/ta_eos/refit/tae_fit.sh {{run_dir}}", ["TAE-dump"], ["PASS", "FAIL", "INCONCLUSIVE", "FAILED"], 1800,
  *CPLT, "fable-upb-staging/regression/ta_eos/refit",
  "REPAIR of the TAE chain: TAE-fit allows dependency status 'COMPLETE', but the worker maps a pass_statuses hit to queue "
  "status PASS, so TAE-fit can never start. This entry runs the SAME script (tae_fit.sh, unchanged) after TAE-dump; it "
  "writes PREFLIGHT_FAILED itself when the dump is missing. Original TAE-* entries untouched (they stay PENDING).")
e("PX-rebind-kab", f"{J} rebind-kab {{run_dir}}", ["KC-kab1c-twin-lora"], ["PASS"], 1200, *CPLT, "fable-upb-staging/regression/power_x",
  "CPU: K2 c4000 and KC t4000 deltas bound to the extended plan run/kab1c_x by px_rebind.py (training roles identical, guard unchanged).")
e("PX-kab-eval", f"NL={S}/run/kab1c_x ITEMS=2000 DELTAS='t4000=PX-rebind-kab:kc_004000 k2c4000=PX-rebind-kab:k2_004000' bash {S}/jobs/ta2_eval.sh {{run_dir}}",
  ["PX-rebind-kab"], ["PASS"], 18000, *GEN, "fable-upb-staging/jobs",
  "Extended Kabyle evaluation (1,346 items x seeds 11/12): base + KC t4000 + K2 c4000. ~1.2 GPU-h est.")
e("PX-kab-probes", f"{J} probes {{run_dir}} PX-kab-eval kab t4000 k2c4000", ["PX-kab-eval"], ["PASS", "INCONCLUSIVE"], 3600,
  ["PASS"], ["FAIL"], "fable-upb-staging/regression/power_x", "preserve_gate + detached Kabyle probe scoring (extended manifest flags).")
e("PX-rebind-k1", f"{J} rebind-k1 {{run_dir}}", [], None, 1200, *CPLT, "fable-upb-staging/regression/power_x",
  "CPU: K1 lora4000 (known-bad reference) bound to run/kab1b_x.")
e("PX-k1-eval", f"NL={S}/run/kab1b_x ITEMS=2000 DELTAS='lora4000=PX-rebind-k1:k1_004000' bash {S}/jobs/ta2_eval.sh {{run_dir}}",
  ["PX-rebind-k1"], ["PASS"], 10800, *GEN, "fable-upb-staging/jobs",
  "K1 reference on the extended h set (751 items x 2 seeds): base + K1 lora4000; pre-registered to FAIL. ~0.45 GPU-h est.")
e("PX-k1-probes", f"{J} probes {{run_dir}} PX-k1-eval kab lora4000", ["PX-k1-eval"], ["PASS", "INCONCLUSIVE"], 3600,
  ["PASS"], ["FAIL"], "fable-upb-staging/regression/power_x", "preserve_gate + detached Kabyle probe scoring.")
e("PX-rebind-ta", f"{J} rebind-ta {{run_dir}}", ["TAE2-fit"], ["PASS", "FAIL", "INCONCLUSIVE", "FAILED"], 1200, *CPLT,
  "fable-upb-staging/regression/power_x", "CPU: B11 lora4000 (required) + TAE refit candidate (only if TAE2-fit COMPLETE) bound to run/ta3_x.")
e("PX-ta-eval", f"NL={S}/run/ta3_x ITEMS=2000 DELTAS='lora4000eh=PX-rebind-ta:tae_004000 lora4000=PX-rebind-ta:b11_004000' bash {S}/jobs/ta2_eval.sh {{run_dir}}",
  ["PX-rebind-ta"], ["PASS"], 12600, *GEN, "fable-upb-staging/jobs",
  "Extended Tamil evaluation (570 planned items x 2 seeds): base + lora4000eh (if present) + B11 lora4000. ~0.55 GPU-h est.")
e("PX-ta-probes", f"{J} probes {{run_dir}} PX-ta-eval ta lora4000eh lora4000", ["PX-ta-eval"], ["PASS", "INCONCLUSIVE"], 3600,
  ["PASS"], ["FAIL"], "fable-upb-staging/regression/power_x", "preserve_gate + detached Tamil probe scoring.")
e("PX-kab-fullgate", f"WAIT_S=14000 SELECT_FALLBACK=k2c4000 bash {S}/jobs/adapt_gate.sh {{run_dir}} PX-kab-eval kab t4000 k2c4000",
  ["PX-kab-probes"], ANY, 18000, ["PASS"], ["FAIL"], "fable-upb-staging/jobs",
  "FULL gate on the extended Kabyle set: KC t4000 decides; if not PASS, K2 c4000 decides (fixed order); status = selected verdict.")
e("PX-k1-fullgate", f"WAIT_S=12000 bash {S}/jobs/adapt_gate.sh {{run_dir}} PX-k1-eval kab lora4000",
  ["PX-k1-probes"], ANY, 16000, ["PASS"], ["FAIL"], "fable-upb-staging/jobs", "FULL gate, K1 reference (expected FAIL).")
e("PX-ta-fullgate", f"WAIT_S=12000 SELECT_FALLBACK=lora4000 bash {S}/jobs/adapt_gate.sh {{run_dir}} PX-ta-eval ta lora4000eh lora4000",
  ["PX-ta-probes"], ANY, 16000, ["PASS"], ["FAIL"], "fable-upb-staging/jobs",
  "FULL gate on the extended Tamil set: TAE refit candidate decides; if not PASS, B11 lora4000 decides (fixed order).")
e("PX-sel-kab", f"{J} select {{run_dir}} kab", ["PX-kab-fullgate", "PX-k1-fullgate"], ANY, 600,
  ["PASS"], ["NO_CANDIDATE_PASSED", "REFERENCE_SANITY_FAILED", "PREFLIGHT_FAILED"], "fable-upb-staging/regression/power_x",
  "Selector: PASS only if PX-kab-fullgate is PASS (KC preferred, else K2) AND K1 is FAIL; writes regression/power_x/selection_kab.json.")
e("PX-sel-ta", f"{J} select {{run_dir}} ta", ["PX-ta-fullgate"], ANY, 600,
  ["PASS"], ["NO_CANDIDATE_PASSED", "PREFLIGHT_FAILED"], "fable-upb-staging/regression/power_x",
  "Selector: PASS only if PX-ta-fullgate is PASS (TAE refit preferred, else B11); writes regression/power_x/selection_ta.json.")
e("PX-costs", f"{J} costs {{run_dir}}", ["PX-sel-kab", "PX-sel-ta"], ANY + ["PREFLIGHT_FAILED"], 600, ["COMPLETE"], [],
  "fable-upb-staging/regression/power_x", "Actual GPU job walls / generation seconds of TAE-dump and the PX evaluations -> regression/power_x/px_costs.json.")
json.dump(E, open("entries_px.json", "w"), indent=1, ensure_ascii=False)
print(len(E), [x["id"] for x in E])
