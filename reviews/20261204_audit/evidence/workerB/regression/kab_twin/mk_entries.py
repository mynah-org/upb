import json
S = "/home/gabriele/fable-upb-staging"
ALL = ["PASS", "FAIL", "INCONCLUSIVE", "FAILED", "SKIPPED", "COMPLETE"]
E = [
 {"id": "K2-kab1c-lora", "status": "PENDING",
  "command": f"bash {S}/regression/kab_twin/k2_train.sh {{run_dir}}",
  "depends": ["AGK2-kab1b-lora4000-fullgate"], "allow_dependency_status": ALL, "timeout_s": 14400,
  "result_file": "{run_dir}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": ["PREFLIGHT_FAILED"],
  "package": "fable-upb-staging/regression/kab_twin",
  "hypothesis": "Kabyle h -> ħ over-application fix: K1 (lora, 4000 steps, seed 20261201, corrected replay, r1_nl_train.sh) with the ONLY change that h-bearing Kabyle rows get weight 3 in the target pool (run/kab1c: 450 fed h rows x3, 148 never-fed h rows x3; h:ħ draw-weighted exposure 476:1707 -> 1896:2107). In-job CPU preflights (plan sha, plan PASS, STIT preflight) then the unchanged GPU dry-run preflight. Order: after AGK2 (any terminal status)."},
 {"id": "K2-kab1c-eval", "status": "PENDING",
  "command": f"NL={S}/run/kab1c ITEMS=120 DELTAS=c4000=K2-kab1c-lora:004000 c1500=K2-kab1c-lora:001500 bash {S}/jobs/ta2_eval.sh {{run_dir}}",
  "depends": ["K2-kab1c-lora"], "allow_dependency_status": ["PASS"], "timeout_s": 10800,
  "result_file": "{run_dir}/results.json", "pass_statuses": ["PARTIAL", "COMPLETE", "PASS"], "fail_statuses": ["PREFLIGHT_FAILED"],
  "package": "fable-upb-staging/jobs",
  "hypothesis": "Readout of K2 on the K1 evaluation items (eval roles of kab1c = kab1b verbatim, ITEMS=120, seeds 11/12): base + c4000 + c1500."},
 {"id": "GK3-kab1c-gate", "status": "PENDING",
  "command": f"bash {S}/jobs/preserve_gate.sh {{run_dir}} K2-kab1c-eval kab c4000 c1500",
  "depends": ["K2-kab1c-eval"], "allow_dependency_status": ["PASS", "INCONCLUSIVE"], "timeout_s": 1800,
  "result_file": "{run_dir}/results.json", "pass_statuses": ["PASS"], "fail_statuses": ["FAIL"],
  "package": "fable-upb-staging/jobs",
  "hypothesis": "GATE: content preservation of K2 + detached Kabyle probe scoring (input of the full gate)."},
 {"id": "AGK3-kab1c-c4000-fullgate", "status": "PENDING",
  "command": f"WAIT_S=9000 bash {S}/jobs/adapt_gate.sh {{run_dir}} K2-kab1c-eval kab c4000 c1500",
  "depends": ["GK3-kab1c-gate"], "allow_dependency_status": ALL, "timeout_s": 12600,
  "result_file": "{run_dir}/results.json", "pass_statuses": ["PASS"], "fail_statuses": ["FAIL"],
  "package": "fable-upb-staging/jobs",
  "hypothesis": "FULL adaptation gate (frozen rule sha dd3d752c, unchanged) on K2-kab1c-eval, c4000 decides, c1500 reported. Replacement candidate for AGK2 (owner decides any rebinding of CUM-prep)."},
 {"id": "K2-kab1c-costs", "status": "PENDING",
  "command": f"{S}/cpu.sh {S}/regression/kab_twin/k2_costs.py {{run_dir}}",
  "depends": ["AGK3-kab1c-c4000-fullgate"], "allow_dependency_status": ALL, "timeout_s": 600,
  "result_file": "{run_dir}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": [],
  "package": "fable-upb-staging/regression/kab_twin",
  "hypothesis": "CPU: actual GPU seconds of the K2 chain + h / ħ cells next to K1 -> regression/kab_twin/k2_costs.{json,txt}."},
]
json.dump(E, open(f"{S}/regression/kab_twin/entries_k2.json", "w"), ensure_ascii=False, indent=1)
print(len(E))
