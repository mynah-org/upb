import json
J = "/home/gabriele/fable-upb-staging/regression/enc_cond/jobs"
gate_note = (" Gate choice: E1 is forward-only and cannot rule out a training effect; the causal test is the retrain itself,"
             " and the E1-E4 chain fits in ~3-4 GPU-hours (retrain alone ~1.2-2 h, < 4 h), so E3 runs after E1 PASS"
             " (OVERLAP_DEPENDENT), FAIL (NO_EVIDENCE) or INCONCLUSIVE; it does NOT run if E1 crashed (FAILED).")
e = [
    {"id": "E3-enc-clean-retrain", "status": "PENDING", "command": "TAG=clean bash " + J + "/e3.sh {run_dir}",
     "depends": ["E1-enc-overlap-diag"], "allow_dependency_status": ["PASS", "INCONCLUSIVE", "FAIL"], "timeout_s": 18000,
     "result_file": "{run_dir}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": [],
     "hypothesis": "Matched retrain of released UPB-23 seed1 (C3-cpe23-full-factorized recipe: 6000 steps, seed 20261201, lr 5e-4,"
                   " d_enc 256, trim 0.10,0.15) on data/mls23clean (every overlapping row split: prompt = start, target = rest,"
                   " transcript cut at the aligned word boundary; 7612/8718 rows, 14.1/21.1 h). Checkpoint ->"
                   " checkpoints/enc_cond/UPB-23-clean-seed1-<run>." + gate_note,
     "package": "fable-upb-staging/jobs"},
    {"id": "E4-enc-clean-eval", "status": "PENDING",
     "command": "bash " + J + "/e4.sh {run_dir} E3-enc-clean-retrain E3b-enc-ovlctl-retrain",
     "depends": ["E3-enc-clean-retrain"], "allow_dependency_status": ["PASS"], "timeout_s": 7200,
     "result_file": "{run_dir}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": [],
     "hypothesis": "Released UPB-23 seed1 vs clean retrain vs backbone table on CLEAN conditioning only (data/mls23clean/test:"
                   " continuation splits + independent reader prompts), same items and seeds 11/12, all 23 languages, wav2vec2"
                   " recogniser; paired PER / first-phone / empties / cap / frames / voice_cos per language; calibrated cs de en"
                   " es fr it reported apart. Output regression/night/E4_clean_retrain.{txt,json}. Includes the overlap-control"
                   " arm only if E3b already finished (normally it has not).",
     "package": "fable-upb-staging/jobs"},
    {"id": "E3b-enc-ovlctl-retrain", "status": "PENDING", "command": "TAG=ovlctl bash " + J + "/e3.sh {run_dir}",
     "depends": ["E1-enc-overlap-diag", "E3-enc-clean-retrain"], "allow_dependency_status": ["PASS", "INCONCLUSIVE", "FAIL"],
     "timeout_s": 18000, "result_file": "{run_dir}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": [],
     "hypothesis": "Control for the E3 confound (clean targets lose the first ~5 s: 14.1 vs 21.1 h): identical rows, targets,"
                   " transcripts and hours as data/mls23clean, but split rows use the head of their own (rest) target as prompt"
                   " (the overlap of the released recipe). clean - ovlctl isolates the conditioning. Same recipe and seed."
                   " Runs after E4 (queue order).",
     "package": "fable-upb-staging/jobs"},
    {"id": "E4b-enc-clean-vs-ovlctl-eval", "status": "PENDING",
     "command": "REQUIRE_OVL=1 OUTP=/home/gabriele/fable-upb-staging/regression/night/E4b_clean_vs_ovlctl bash " + J
                + "/e4.sh {run_dir} E3-enc-clean-retrain E3b-enc-ovlctl-retrain",
     "depends": ["E3b-enc-ovlctl-retrain", "E3-enc-clean-retrain"], "allow_dependency_status": ["PASS"], "timeout_s": 9000,
     "result_file": "{run_dir}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": [],
     "hypothesis": "Same evaluation as E4 with the overlap-control arm added (teacher, released seed1, clean retrain,"
                   " overlap-control retrain; same items and seeds): dCond = clean - ovlctl is the conditioning effect at"
                   " matched targets and hours. Output regression/night/E4b_clean_vs_ovlctl.{txt,json}.",
     "package": "fable-upb-staging/jobs"},
]
json.dump(e, open("entries_e3e4.json", "w"), indent=1)
print(len(e))
