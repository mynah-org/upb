#!/usr/bin/env python3
"""Queue entries for CUM3 (cumulative acquisition unlocked by the extended-set selectors). Writes entries_cum3.json."""
import json
S = "/home/gabriele/fable-upb-staging"; J = f"bash {S}/regression/cumulative3/cum3_jobs.sh"; PKG = "fable-upb-staging/regression/cumulative3"
TERM = ["PASS", "FAIL", "INCONCLUSIVE", "FAILED"]
LIM = (" Frozen gate rule sha dd3d752c unchanged. Limitations kept in every results.json: leakage_evaluator_uncalibrated, "
       "contrast_original_languages_not_measured, probes validated on Kabyle / Tamil speech only, no listening.")
CPLT = (["COMPLETE"], ["PREFLIGHT_FAILED", "INCOMPLETE", "FAILED"])
E = []
def e(i, cmd, dep, allow, t, ps, fs, hyp):
    E.append({"id": i, "status": "PENDING", "command": cmd, "depends": dep, "allow_dependency_status": allow, "timeout_s": t,
              "result_file": "{run_dir}/results.json", "pass_statuses": ps, "fail_statuses": fs, "package": PKG, "hypothesis": hyp + LIM})
e("CUM3-prep", f"{J} prep {{run_dir}}", ["PX-sel-ta", "PX-sel-kab"], ["PASS"], 3600, *CPLT,
  "Milestone C start, bound to the EXTENDED-set selections (owner instruction 2026-12-04: GO only if the contrastive Kabyle and "
  "the EOS-repaired Tamil candidates - or their fixed fallbacks K2 / B11 - pass the required gates). Runs ONLY if PX-sel-ta AND "
  "PX-sel-kab are PASS (INCONCLUSIVE never unlocks). Merges B11 lora4000 (never a refitted head) into run/cum_tk3/models/, "
  "re-checks plans / rows, writes run/cum_tk3/selection.json with the gate flags (unlocked under those limitations). CPU.")
prev_eval = None
for arm, tt in (("seqR", 5400), ("joint", 9000), ("seqN", 5400)):
    if arm == "seqR":
        e(f"CUM3-{arm}-train", f"{J} train {{run_dir}} {arm}", ["CUM3-prep"], ["PASS"], tt, *CPLT,
          f"CUM3 {arm}: Kabyle stage on the merged Tamil backbone with 700 Tamil rehearsal rows, the SELECTED Kabyle recipe "
          "(K2 balanced: train_r1.py; KC: train_r1_twin.py h:ħ w 5e-4 margin 6.0), data run/kab1c, 4000 steps. GPU dry run in job.")
    else:
        e(f"CUM3-{arm}-train", f"{J} train {{run_dir}} {arm}", ["CUM3-prep", prev_eval], TERM, tt, *CPLT,
          f"CUM3 {arm} ({'Mixed23 -> one adapter on Tamil x2 + Kabyle, 8000 steps' if arm == 'joint' else 'forgetting control without rehearsal, 4000 steps'}); "
          "starts after the previous arm's evaluation whatever its status; in-job preflight requires run/cum_tk3/selection.json "
          "(written only by a COMPLETE CUM3-prep).")
    e(f"CUM3-{arm}-eosdump", f"{J} eosdump {{run_dir}} {arm} CUM3-{arm}-train", [f"CUM3-{arm}-train"], ["PASS"], 3600, *CPLT,
      f"CUM3 {arm}: only if the selected Tamil checkpoint carries a refitted EOS head: EOS trajectories of THIS cumulative model "
      "(same procedure as TAE-dump, ~17 GPU-min); otherwise a no-op COMPLETE.")
    e(f"CUM3-{arm}-eosfit", f"{J} eosfit {{run_dir}} {arm} CUM3-{arm}-train CUM3-{arm}-eosdump", [f"CUM3-{arm}-eosdump"], ["PASS"], 1800, *CPLT,
      f"CUM3 {arm}: CPU head refit (eos_fit_copy.py unchanged) + arm delta + head delta (never a training parent); no-op if no refit.")
    e(f"CUM3-{arm}-eval", f"{J} eval {{run_dir}} {arm} CUM3-{arm}-train CUM3-{arm}-eosfit", [f"CUM3-{arm}-eosfit"], ["PASS"], 9000, *CPLT,
      f"CUM3 {arm}: generation on the declared extended-set subset (1,021 items x seeds 11/12: Tamil original + new short / matched "
      "long, Kabyle original + all h-bearing items, original replay); base + arm (~37 GPU-min).")
    prev_eval = f"CUM3-{arm}-eval"
for arm in ("seqR", "joint", "seqN"):
    e(f"CUM3-{arm}-readout", f"{J} readout {{run_dir}} {arm} CUM3-{arm}-eval", [f"CUM3-{arm}-eval"], ["PASS"], 21600, ["PASS"], ["FAIL"],
      f"CPU readout of CUM3 {arm}: combine3 (base / ta_orig / kab_orig from PX-ta-eval / PX-kab-eval = the checkpoints that passed "
      "the extended gates) -> preservation -> STIT -> probes -> FULL GATE with --prior ta:ta_orig --prior kab:kab_orig "
      "(cumulative forgetting + twin confusion in both languages) -> costs3 + summary. Status = gate verdict.")
e("CUM3-costs", f"{J} costs {{run_dir}}", ["CUM3-seqR-readout", "CUM3-joint-readout", "CUM3-seqN-readout"], TERM, 1800, ["COMPLETE"], [],
  "Actual GPU seconds per CUM3 arm (train + EOS dump + eval job walls) -> regression/night/acquisition_costs3.{json,txt}; summary.")
json.dump(E, open("entries_cum3.json", "w"), indent=1, ensure_ascii=False)
print(len(E), [x["id"] for x in E])
