import json, sys
S = "/home/gabriele/fable-upb-staging/regression"
ANY = ["PASS", "FAIL", "INCONCLUSIVE", "FAILED"]
base = {"status": "PENDING", "result_file": "{run_dir}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": []}
main = [dict(base, id="U2-voice-prompt-decomposition", command=f"bash {S}/reuse_u2/u2_job.sh {{run_dir}}",
             depends=["H1KVX-kabvoice-power"], allow_dependency_status=ANY, timeout_s=16200,
             hypothesis="Roadmap U2, generation only, NO training: decompose the H1 voice gate with scrambled voice prompts (40-80 ms segment re-ordering; 15-25 ms descriptive) for Kabyle and host voices on the H1KV-x pairs; candidate kab+realign vs floor base+upb (+ table, replay); intact cells re-used from H1 / H1KV / H1KVX. Pre-registered regression/reuse_u2/PREREG_U2_20261204.md (amended before generation). Outputs regression/night/U2*. Budget 3300 s generation.",
             package="fable-upb-staging/regression/reuse_u2")]
ho = "'ðˤ,ðˤː'"
ne = "'ðˤ,ðˤː,zˤ,zˤː,sˤ,sˤː,tˤ,tˤː,rˤ,rˤː'"
R = f"bash {S}/holdout_u3/u3_realign.sh {{run_dir}}"
P = "Pre-registered regression/holdout_u3/PREREG_U3_20261204.md."
lane2 = [
    dict(base, id="U3-ho-realign800", command=f"ARMDATA=ho HOLDOUT={ho} {R}", depends=[], allow_dependency_status=["PASS"], timeout_s=5400,
         hypothesis=f"Roadmap U3 = Q5, training (encoder only): KR2 recipe realignment with every ðˤ row removed (row- and step-matched, other emphatics kept). {P}",
         package="fable-upb-staging/regression/holdout_u3"),
    dict(base, id="U3-sh-realign800", command=f"ARMDATA=ho HOLDOUT={ho} INIT={S}/holdout_u3/init_shuffled CPE_ARM=contextual_shuffled_features {R}",
         depends=["U3-ho-realign800"], allow_dependency_status=ANY, timeout_s=5400,
         hypothesis=f"Roadmap U3 control: same data / steps as U3-ho with deranged phone-to-feature mapping (released weights, shuffled-features arm). {P}",
         package="fable-upb-staging/regression/holdout_u3"),
    dict(base, id="U3-ne-realign800", command=f"ARMDATA=ne HOLDOUT={ne} {R}",
         depends=["U3-sh-realign800"], allow_dependency_status=ANY, timeout_s=5400,
         hypothesis=f"Roadmap U3 secondary control: realignment with NO pharyngealised segment in any row (pharyngealized column untrained), row- and step-matched. {P}",
         package="fable-upb-staging/regression/holdout_u3"),
    dict(base, id="U3-holdout-eval", command=f"bash {S}/holdout_u3/u3_eval.sh {{run_dir}}",
         depends=["U3-ne-realign800"], allow_dependency_status=ANY, timeout_s=14400,
         hypothesis=f"Roadmap U3 readout: KR4 access generation (unchanged kab_access.py, 300 Kabyle items) with the U3 encoders, calibrated probe scoring, pre-registered readout (ceiling KR2, floor released encoder). Outputs regression/night/U3_holdout*. {P}",
         package="fable-upb-staging/regression/holdout_u3"),
]
json.dump(main, open(sys.argv[1] + "/u2_entries.json", "w"), ensure_ascii=False, indent=1)
json.dump(lane2, open(sys.argv[1] + "/u3_entries.json", "w"), ensure_ascii=False, indent=1)
print("ok")
