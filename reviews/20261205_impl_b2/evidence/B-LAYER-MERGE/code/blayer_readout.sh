#!/bin/bash
# B-LAYER-MERGE readout (CPU lane 2; PREREG_BLAYER.md). usage: blayer_readout.sh RUN_DIR
# Same frozen primitives as weekend_dgx2/wk_readout.sh + arm_readout.sh + b30us_readout.sh (ssl_probe_score.py,
# kab_probe_score.py, cmerge_readout.py, wk_triage.py, assert_inputs.py; all unchanged), outputs under
# weekend2_dgx2/out/BLAYER only. Pairs (candidate in the "cmerge" role, comparator in BOTH single roles):
# ls-sum11 (primary), ls-nms, nms-sum11, ls-conflict, + ls / nms vs the specialists (standard singles).
set +e
RD=$1; S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend2_dgx2; WK=$S/regression/weekend_dgx2; E=/home/gabriele/upb-remote-evacuation-20261129
O=$W/out/BLAYER; mkdir -p $RD; AI="python3 $S/jobs/assert_inputs.py"
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'taxonomy':sys.argv[2],'note':sys.argv[3]},open(sys.argv[4],'w'),indent=1)" "$1" "$2" "$3" "$RD/results.json"; echo "$1 $2: $3"; exit 0; }
[ -e $O ] && res PREFLIGHT_FAILED BLOCKED "output exists $O"
GR=$(ls -d $E/worker-runtime/dgx2*/runs/W2-BLAYER-EVAL-2* 2>/dev/null | sort | tail -1)
python3 -c "import json,sys;sys.exit(0 if json.load(open('$GR/results.json')).get('status')=='COMPLETE' else 1)" 2>/dev/null || res PREFLIGHT_FAILED BLOCKED "no complete W2-BLAYER-EVAL run"
mkdir -p $O; echo "GR=$GR" > $O/inputs.txt
SYS="ls nms sum11 conflict ta_orig kab_orig base b30us"
python3 - $GR/dev/results.json $O/dev_results.json $SYS <<'PY'
import json, sys
j = json.load(open(sys.argv[1])); keep = set(sys.argv[3:])
recs = [r for r in j["records"] if r["model"] in keep]
assert {r["model"] for r in recs} == keep, sorted(keep - {r["model"] for r in recs})
json.dump({**{k: v for k, v in j.items() if k != "records"}, "records": recs}, open(sys.argv[2], "w"), ensure_ascii=False)
print("dev records", len(recs))
PY
[ $? = 0 ] || res INCONCLUSIVE TECHNICAL_FAILURE "dev system set incomplete"
sha256sum $O/dev_results.json $S/regression/ssl_probe_score.py $S/regression/kab_acq/kab_probe_score.py $S/regression/cumulative3/cmerge_readout.py $WK/wk_triage.py $W/blayer/code/blayer_decide.py >> $O/inputs.txt
(PROBE_TOKENS_OUT=$O/probes_ta_tokens.jsonl timeout 10000 $S/cpu.sh $S/regression/ssl_probe_score.py $O/dev_results.json $S/regression/ta_acq/ssl_probe_v2 \
   $S/run/ta2/ta_train_used.jsonl $O/probes_ta.json > $O/probes_ta.log 2>&1) &
timeout 10000 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $O/dev_results.json $O/probes_kab.json --manifest $S/run/kab1/kab_train.jsonl \
  --manifest $S/run/kab1c_x/kab_eval.jsonl --threads 6 --tokens-out $O/probes_kab_tokens.jsonl > $O/probes_kab.log 2>&1 &
timeout 10000 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $GR/devx_cand/results.json $O/probes_devx_new.json --manifest $S/weekend/shared/devx/devx_manifest.jsonl \
  --manifest $S/run/kab1/kab_train.jsonl --manifest $S/run/kab1c_x/kab_eval.jsonl --threads 6 --tokens-out $O/probes_devx_new_tokens.jsonl > $O/probes_devx.log 2>&1 &
for pair in "ls:sum11" "nms:sum11" "ls:nms"; do c=${pair%%:*}; x=${pair##*:}
  timeout 3600 $S/cpu.sh $WK/wk_triage.py $GR/dev $O/triage_dev_${c}_vs_$x.json "*=$x" $c > $O/triage_dev_${c}_vs_$x.log 2>&1 &
  timeout 3600 $S/cpu.sh $WK/wk_triage.py $GR/stress $O/triage_stress_${c}_vs_$x.json "*=$x" $c > $O/triage_stress_${c}_vs_$x.log 2>&1 &
done
wait
grep -q '^DONE' $O/probes_ta.log && grep -q KAB_PROBE_SCORE_DONE $O/probes_kab.log && grep -q KAB_PROBE_SCORE_DONE $O/probes_devx.log || res INCONCLUSIVE TECHNICAL_FAILURE "probe scoring incomplete"
derive() {  # derive SRC_TA SRC_KAB OUTDIR CAND COMP : cand -> cmerge, comp -> both singles (or standard singles if COMP = specialists), base kept
  python3 - "$@" <<'PY'
import json, sys
src_ta, src_kab, out, cand, comp = sys.argv[1:]
import os; os.makedirs(out, exist_ok=True)
for src, f in ((src_ta, "probes_ta_tokens.jsonl"), (src_kab, "probes_kab_tokens.jsonl")):
    n = {"cmerge": 0, "single": 0}
    with open(f"{out}/{f}", "w", encoding="utf-8") as w:
        for l in open(src, encoding="utf-8") if src else []:
            t = json.loads(l); m = t["model"]
            if m == cand:
                w.write(json.dumps({**t, "model": "cmerge"}, ensure_ascii=False) + "\n"); n["cmerge"] += 1
            elif m == "base":
                w.write(l if l.endswith("\n") else l + "\n")
            elif comp == "specialists" and m in ("ta_orig", "kab_orig"):
                w.write(l if l.endswith("\n") else l + "\n"); n["single"] += 1
            elif m == comp:
                for s in ("ta_orig", "kab_orig"):
                    w.write(json.dumps({**t, "model": s}, ensure_ascii=False) + "\n")
                n["single"] += 1
    print(out, f, n)
PY
}
: > $O/empty.jsonl
for pair in "ls:sum11" "ls:nms" "nms:sum11" "ls:conflict" "ls:specialists" "nms:specialists"; do c=${pair%%:*}; x=${pair##*:}; D=$O/dev_${c}_vs_$x
  derive $O/probes_ta_tokens.jsonl $O/probes_kab_tokens.jsonl $D $c $x > $D.derive.log 2>&1
  timeout 3600 $S/cpu.sh $S/regression/cumulative3/cmerge_readout.py $S/weekend/shared/dev.json $D/probes_ta_tokens.jsonl $D/probes_kab_tokens.jsonl \
    $O/probes_ta.json $GR/parity.json $D/CMERGE > $D/readout.log 2>&1
  printf "# NOTE: 'cmerge' = %s; singles ta_orig / kab_orig = %s\n" $c $x > $D/README.txt
done
# DEVX: new LS / NMS tokens joined with the existing DEVX tokens (same generator / probe; weekend_dgx2 read-only)
cat $WK/out/DEVX/probes_kab_tokens.jsonl $WK/out/DEVX_B30US/probes_kab_new_tokens.jsonl $O/probes_devx_new_tokens.jsonl > $O/devx_kab_tokens.jsonl
python3 -c "import json;json.dump({'status':'PASS','summary':{'note':'DEVX: same generator, no parity rows (exploratory)'}},open('$O/parity_na.json','w'))"
for pair in "ls:sum11" "ls:nms" "nms:sum11" "ls:kab_orig" "nms:kab_orig"; do c=${pair%%:*}; x=${pair##*:}; D=$O/devx_${c}_vs_$x
  derive "" $O/devx_kab_tokens.jsonl $D $c $x > $D.derive.log 2>&1
  timeout 3600 $S/cpu.sh $S/regression/cumulative3/cmerge_readout.py $S/weekend/shared/devx/devx.json $O/empty.jsonl $D/probes_kab_tokens.jsonl \
    $WK/out/B25_dev/probes_ta.json $O/parity_na.json $D/CMERGE > $D/readout.log 2>&1
done
timeout 1800 $S/cpu.sh $W/blayer/code/blayer_decide.py $O > $O/decide.log 2>&1 || res INCONCLUSIVE TECHNICAL_FAILURE "decision step failed (decide.log)"
cp $O/DECISION.json $RD/DECISION.json
python3 -c "import json,sys;d=json.load(open('$O/DECISION.json'));json.dump({'status':'COMPLETE','taxonomy':'PASS','h_layer':d['h_layer'],'decision':'$O/DECISION.json'},open('$RD/results.json','w'),indent=1)"
cat $O/decide.log; echo JOB_DONE
