#!/bin/bash
# B40 pre-generation (fills the GPU while the B30 dev readout runs on lane 2): renders every candidate that can still be
# frozen for B40 - the two B30 600-step exports and the B25 dev-selected arm (if any) - on hold (seeds 11/12), stress
# (11/12) and the host q|k held panel (seed 11), same generator / settings as b40_gen.sh cand. Nothing is scored or looked
# at here; the B40 candidate is still frozen from dev decisions only (wk_pick.py), and b40_gen.sh cand reuses these outputs
# only on an exact delta-sha match (exact-identity cache). usage: b40_pregen.sh RUN_DIR
set +e
RD=$1; SLOT=B40; JOB=B40-pregen; NEED=40
source /home/gabriele/fable-upb-staging/regression/weekend_dgx2/wk_head.sh
mkdir -p $RD; G=$WK/wk_gen.py
(cd $SH && sha256sum -c --quiet SPLITS_SHA256SUMS) || res PREFLIGHT_FAILED "frozen splits changed"
B30=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B30-train-2* 2>/dev/null | sort | tail -1)
C=(); for a in uniform targeted; do f=$B30/export/${a}600/delta_${a}600.safetensors; [ -s "$f" ] && C+=("${a}600=$f"); done
B3M=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B30M-train-2* 2>/dev/null | sort | tail -1)
f=$B3M/export/b30m600/delta_b30m600.safetensors; [ -n "$B3M" ] && [ -s "$f" ] && C+=("b30m600=$f")
d25=$WK/out/B25_dev/DECISION.json
S25=$(python3 -c "import json;print(json.load(open('$d25')).get('selected') or '')" 2>/dev/null)
[ -n "$S25" ] && C+=("$S25=$SH/b25_deltas/delta_$S25.safetensors")
[ ${#C[@]} -gt 0 ] || res SKIPPED "no candidate deltas to pre-generate"
for c in "${C[@]}"; do
  n=${c%%=*}; f=${c#*=}; o=$RD/$n; [ -e $o ] && continue; mkdir -p $o; sha256sum $f > $o/delta.sha256
  $PY $G $SH/hold.json $o/cand cuda --system $n=$f --cond host --seed 11 --seed 12 > $o/cand.log 2>&1
  $PY $G $SH/stress.json $o/stress_cand cuda --system $n=$f --cond host --seed 11 --seed 12 > $o/stress_cand.log 2>&1
  GEN_BUDGET_S=900 $PY $G $S/regression/u7_redundancy/eval_items.json $o/h1 cuda --system $n=$f --cond host --seed 11 --only-roles h1_qk_held > $o/h1.log 2>&1
done
python3 -c "import json,glob;json.dump({'status':'COMPLETE','slot':'B40','pregenerated':sorted(p.split('/')[-2] for p in glob.glob('$RD/*/cand/results.json'))},open('$RD/results.json','w'),indent=1)"
echo JOB_DONE
