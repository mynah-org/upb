#!/bin/bash
# Weekend DGX2 CPU readout of a same-run generation (B25 dev / B30 dev / B40 hold). usage:
#   wk_readout.sh RUN_DIR GEN_RUN_DIR ITEMS.json "CAND1,CAND2,..." OUT_TAG [PARITY.json]
# GEN_RUN_DIR has <split>/results.json + per.json (split = dev or hold; the first existing) and stress/.
# Steps: Tamil ssl_probe_v2 + Kabyle probe_L12_neutral with per-token export (as C-MERGE) -> per candidate the FROZEN
# cmerge_readout.py, unchanged, on tokens where that candidate is renamed "cmerge" (singles ta_orig / kab_orig, base) ->
# preservation.py (reference base) -> wk_triage.py on the split (ta vs ta_orig, kab vs kab_orig, replay vs base) and on
# stress (everything vs base) -> wk_decide.py. Outputs under regression/weekend_dgx2/out/OUT_TAG/ (must not exist).
set +e
RD=$1; GR=$2; ITEMS=$3; CANDS=$4; TAG=$5; PAR=${6:-$GR/parity.json}
S=/home/gabriele/fable-upb-staging; WK=$S/regression/weekend_dgx2; O=$WK/out/$TAG; mkdir -p $RD
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'taxonomy':{'PREFLIGHT_FAILED':'BLOCKED','SKIPPED':'BLOCKED','INCONCLUSIVE':'INCONCLUSIVE'}.get(sys.argv[1],sys.argv[1]),'note':sys.argv[2]},open(sys.argv[3],'w'),indent=1)" "$1" "$2" "$RD/results.json"; echo "$1: $2"; exit 0; }
[ -e $O ] && res PREFLIGHT_FAILED "output exists $O"
SPL=$(for s in dev hold; do [ -s $GR/$s/per.json ] && echo $s && break; done)
[ -n "$SPL" ] || res PREFLIGHT_FAILED "no dev/hold per.json in $GR"
mkdir -p $O; G=$GR/$SPL; echo "split $SPL gen $G" > $O/inputs.txt; sha256sum $ITEMS $G/results.json $G/per.json $WK/wk_triage.py $WK/wk_decide.py >> $O/inputs.txt
if [ -n "${WK_PROBES_FROM:-}" ]; then  # smoke hook only (never set in queued jobs): reuse existing probe outputs
  for f in probes_ta.json probes_ta_tokens.jsonl probes_kab.json probes_kab_tokens.jsonl probes_ta.log probes_kab.log; do cp $WK_PROBES_FROM/$f $O/; done
else
(PROBE_TOKENS_OUT=$O/probes_ta_tokens.jsonl timeout 10000 $S/cpu.sh $S/regression/ssl_probe_score.py $G/results.json $S/regression/ta_acq/ssl_probe_v2 \
   $S/run/ta2/ta_train_used.jsonl $O/probes_ta.json > $O/probes_ta.log 2>&1) &
timeout 10000 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $G/results.json $O/probes_kab.json --manifest $S/run/kab1/kab_train.jsonl \
  --manifest $S/run/kab1c_x/kab_eval.jsonl --threads 6 --tokens-out $O/probes_kab_tokens.jsonl > $O/probes_kab.log 2>&1 &
fi
timeout 3600 $S/cpu.sh $S/fable-experiments/r1_acquisition/preservation.py --results $G/results.json --reference-model base --out $O/preservation.json > $O/preservation.log 2>&1 &
timeout 3600 $S/cpu.sh $WK/wk_triage.py $G $O/triage_$SPL.json "ta=ta_orig,kab=kab_orig,*=base" $CANDS > $O/triage_$SPL.log 2>&1 &
if [ -s $GR/stress/per.json ]; then
  ALL=$(python3 -c "import json;print(','.join(sorted({r['model'] for r in json.load(open('$GR/stress/results.json'))['records']}-{'base'})))")
  timeout 3600 $S/cpu.sh $WK/wk_triage.py $GR/stress $O/triage_stress.json "*=base" $ALL > $O/triage_stress.log 2>&1 &
fi
if [ -n "${WK_PAIR:-}" ]; then  # e.g. targeted:uniform -> paired clip-tail difference of two candidate arms (B30)
  CA=${WK_PAIR%%:*}; CB=${WK_PAIR##*:}
  timeout 3600 $S/cpu.sh $WK/wk_triage.py $G $O/triage_pair_${CA}_vs_${CB}.json "*=$CB" $CA > $O/triage_pair.log 2>&1 &
  [ -s $GR/stress/per.json ] && timeout 3600 $S/cpu.sh $WK/wk_triage.py $GR/stress $O/triage_pair_stress_${CA}_vs_${CB}.json "*=$CB" $CA > $O/triage_pair_stress.log 2>&1 &
fi
wait
grep -q '^DONE' $O/probes_ta.log && grep -q KAB_PROBE_SCORE_DONE $O/probes_kab.log || res INCONCLUSIVE "probe scoring incomplete"
for c in ${CANDS//,/ }; do
  mkdir -p $O/cand/$c
  python3 - $O $c <<'PY'
import json, sys
o, c = sys.argv[1:]
for f in ("probes_ta_tokens.jsonl", "probes_kab_tokens.jsonl"):
    with open(f"{o}/cand/{c}/{f}", "w", encoding="utf-8") as w:
        for l in open(f"{o}/{f}", encoding="utf-8"):
            t = json.loads(l)
            if t["model"] == c:
                t["model"] = "cmerge"
            elif t["model"] not in ("ta_orig", "kab_orig", "base"):
                continue
            w.write(json.dumps(t, ensure_ascii=False) + "\n")
PY
  timeout 3600 $S/cpu.sh $S/regression/cumulative3/cmerge_readout.py $ITEMS $O/cand/$c/probes_ta_tokens.jsonl $O/cand/$c/probes_kab_tokens.jsonl \
    $O/probes_ta.json $PAR $O/cand/$c/CMERGE > $O/cand/$c/readout.log 2>&1
done
timeout 600 python3 $WK/wk_decide.py $O/cand $O/triage_$SPL.json $O/triage_stress.json $PAR $O/DECISION $CANDS > $O/decide.log 2>&1
grep -q DECIDE_DONE $O/decide.log || res INCONCLUSIVE "decision step failed (decide.log)"
python3 -c "
import json;d=json.load(open('$O/DECISION.json'));json.dump({'status':'COMPLETE','decision':d['status'],'selected':d['selected'],'arms':{a:v['status'] for a,v in d['arms'].items()},'out':'$O'},open('$RD/results.json','w'),indent=1)"
cat $O/DECISION.txt; echo JOB_DONE
