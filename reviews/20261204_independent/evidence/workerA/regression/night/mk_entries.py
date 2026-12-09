import json
J = "/home/gabriele/fable-upb-staging/jobs"; AL = ["PASS", "FAIL", "INCONCLUSIVE", "FAILED", "SKIPPED", "COMPLETE", "PREFLIGHT_FAILED"]
def e(i, cmd, dep, t, h): return {"id": i, "status": "PENDING", "command": cmd, "depends": dep, "allow_dependency_status": AL, "timeout_s": t, "result_file": "{run_dir}/results.json", "hypothesis": h, "package": "fable-upb-staging/jobs"}
E = [e("A8-analysis", f"bash {J}/night_a8_an.sh {{run_dir}}", ["A8-twobranch-guidance-refit-confirm"], 1800,
       "CPU readout of A8 (about 1 min): eos_confirm_an.py tables on confirm_short / confirm_sent23 plus paired differences of the A8 conditions vs SHORT_SAFE and vs refit2 joint 2x4-then-3 -> regression/night/a8_confirm_{short,sent23}.txt, a8_confirm_summary.json."),
     e("B7-access-score", f"bash {J}/night_b7_score.sh {{run_dir}}", ["B7-access-eval"], 900,
       "Tamil calibrated-probe scores of the B7 encoders (same call as B5b); the CPU scoring (~20-30 min) is launched detached -> regression/night/B7_L12.{json,log}."),
     e("B7-preserve-analysis", f"bash {J}/night_b7_preserve.sh {{run_dir}}", ["B7-access-preserve23"], 900,
       "CPU readout (seconds): paired phone error of every B7 pairing vs the released pairing (Mixed23 + UPB-23) and vs Mixed23's table, calibrated languages / others (exploratory) / per language, bootstrap over items -> regression/night/B7_preserve.{json,txt}."),
     e("A9-guidance-joint-table", f"bash {J}/a9.sh {{run_dir}}", ["B7-access-preserve23", "B7-preserve-analysis"], 7200,
       "One matched guidance-selection table (same items, seeds, prompts, refit-2 EOS head without floor): joint 2, joint 3, joint 2x4-then-3, tv 3, tv 3 x4 then joint 2, vt t3 v1 (3 branches), served SHORT_SAFE as reference; Mixed23 and UPB-23; onset / echo / completeness / EOS / speaker / 23-language sentences as separate columns, branches per frame shown. ~2422 generations, ~80 GPU-min (deadline-guarded) + preflight -> regression/night/a9_guidance_joint.{txt,json}.")]
json.dump(E, open("/home/gabriele/fable-upb-staging/regression/night/queue_entries_night.json", "w"), indent=1); print([x["id"] for x in E])
