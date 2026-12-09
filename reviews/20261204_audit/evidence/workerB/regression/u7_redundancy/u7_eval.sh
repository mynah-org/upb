#!/bin/bash
# U7 evaluation job. usage: u7_eval.sh RUNDIR MODE TRAIN_PREFIX STEP
#   MODE sentinel : in-language kab_q + ar_q (60 items each, seed 11) + host-voice q|k panel (held-out units), 5 systems;
#                   scoring; sentinel readout -> results.json status COMPLETE (GO) or NO_GO (full jobs then never start)
#   MODE inlang   : in-language kab_q + ar_q (150 each, seed 11) + preservation eval_replay (120, seeds 11 12) + frozen
#                   preserve gate per arm (copy of worker B regression/preserve_gate.py, sha cd0f75b7)
#   MODE panel    : full q|k / zˤ|z panel, voices host + kab (all texts) + ar (q|k texts), seed 11; scoring; full readout
#                   (needs the inlang job's outputs)
# Systems: base = Mixed23 + own table (floor); a b c (core arms, required); d (Arabic-without-q control, optional).
set +e
RUNDIR=$1; MODE=$2; TP=$3; STEP=$4
source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh
T0=$(date +%s); export JOB_T0=$T0; mkdir -p $RUNDIR
ITEMS=$U/eval_items.json; NI=${U7_OUT:-$U/out}
# smoke hooks (unset in queued jobs): U7_DEVICE=cpu, U7_MAXI=N (items per role), U7_RUNS=dir, U7_OUT=dir
DEV=${U7_DEVICE:-cuda}; MAXI=(); [ -n "${U7_MAXI:-}" ] && MAXI=(--max-items $U7_MAXI); [ -n "${U7_RUNS:-}" ] && RUNS=$U7_RUNS
SYS=(--system base=base)
for a in a b c d; do
  d=$(latest $TP-$a); f=$d/train/delta_$(printf %06d $STEP).safetensors
  if [ -n "$d" ] && [ -s "$f" ]; then SYS+=(--system $a=$f); echo "system $a = $f"
  elif [ $a = d ]; then echo "SKIPPED optional system d (no checkpoint)"
  else res PREFLIGHT_FAILED "no checkpoint for arm $a ($TP-$a step $STEP)"; fi
done
for f in $ITEMS $U/items_u7.json $U/PREREG_U7_20261204.md $U/u7_gen.py $U/u7_score_inlang.py $U/u7_readout.py; do [ -s $f ] || res PREFLIGHT_FAILED "missing $f"; done
mkdir -p $NI
sha256sum $U/PREREG_U7_20261204.md $U/u7_readout.py $ITEMS $U/items_u7.json | cut -c1-16
MAX_FRAMES=60 timeout 900 $PY $U/u7_gen.py $ITEMS $RUNDIR/preflight $DEV "${SYS[@]:0:4}" --cond host --seed 11 --max-items 1 --only-roles kab_q > $RUNDIR/preflight.log 2>&1 || res PREFLIGHT_FAILED "generation preflight (see preflight.log)"
grep -q '^DONE' $RUNDIR/preflight.log || res PREFLIGHT_FAILED "generation preflight incomplete"
echo PREFLIGHT_OK
case $MODE in
sentinel)
  OUT=$NI/U7S
  [ -e $OUT.json ] && res PREFLIGHT_FAILED "output exists $OUT.json"
  GEN_BUDGET_S=5400 $PY $U/u7_gen.py $ITEMS $RUNDIR/gen_inlang $DEV "${MAXI[@]}" "${SYS[@]}" --cond host --seed 11 --max-items 60 --only-roles kab_q,ar_q > $RUNDIR/gen_inlang.log 2>&1
  grep -q '^DONE' $RUNDIR/gen_inlang.log || res INCONCLUSIVE "in-language generation incomplete"
  GEN_BUDGET_S=7200 $PY $U/u7_gen.py $ITEMS $RUNDIR/gen_panel $DEV "${MAXI[@]}" "${SYS[@]}" --cond host --seed 11 --only-roles h1_qk_held > $RUNDIR/gen_panel.log 2>&1
  grep -q '^DONE' $RUNDIR/gen_panel.log || res INCONCLUSIVE "panel generation incomplete"
  T1=$(date +%s)
  (timeout 7200 $S/cpu.sh $U/u7_score_inlang.py $ITEMS $RUNDIR/gen_inlang/results.json $RUNDIR/inlang > $RUNDIR/score_inlang.log 2>&1) &
  timeout 7200 $S/cpu.sh $S/regression/reuse_h1/h1_score.py $U/items_u7.json $RUNDIR/gen_panel/results.json $RUNDIR/panel_scores.json > $RUNDIR/score_panel.log 2>&1
  wait
  grep -q U7_INLANG_SCORE_DONE $RUNDIR/score_inlang.log && grep -q H1_SCORE_DONE $RUNDIR/score_panel.log || res INCONCLUSIVE "scoring incomplete"
  timeout 1800 $S/cpu.sh $U/u7_readout.py sentinel $U/items_u7.json $RUNDIR/inlang_tokens.jsonl $RUNDIR/panel_scores.json $OUT > $RUNDIR/readout.log 2>&1
  grep -q U7_READOUT_DONE $RUNDIR/readout.log || res INCONCLUSIVE "readout failed"
  python3 -c "
import json
o = json.load(open('$OUT.json'))
json.dump({'status': o['status'], 'go': o['go'], 'go_detail': o['go_detail'], 'gen_s': $T1 - $T0, 'outputs': ['$OUT.txt', '$OUT.json']}, open('$RUNDIR/results.json', 'w'), indent=1, ensure_ascii=False)"
  ;;
inlang)
  [ -e $NI/U7F_gates.json ] && res PREFLIGHT_FAILED "output exists $NI/U7F_gates.json"
  GEN_BUDGET_S=9000 $PY $U/u7_gen.py $ITEMS $RUNDIR/gen_inlang $DEV "${MAXI[@]}" "${SYS[@]}" --cond host --seed 11 --only-roles kab_q,ar_q > $RUNDIR/gen_inlang.log 2>&1
  grep -q '^DONE' $RUNDIR/gen_inlang.log || res INCONCLUSIVE "in-language generation incomplete"
  GEN_BUDGET_S=14000 $PY $U/u7_gen.py $ITEMS $RUNDIR/gen_pres $DEV "${MAXI[@]}" "${SYS[@]}" --cond host --seed 11 --seed 12 --only-roles eval_replay > $RUNDIR/gen_pres.log 2>&1
  grep -q '^DONE' $RUNDIR/gen_pres.log || res INCONCLUSIVE "preservation generation incomplete"
  T1=$(date +%s)
  (timeout 9000 $S/cpu.sh $U/u7_score_inlang.py $ITEMS $RUNDIR/gen_inlang/results.json $RUNDIR/inlang > $RUNDIR/score_inlang.log 2>&1) &
  O=$RUNDIR/gen_pres
  $PY $X/bin/score_recognition.py --results $O/results.json --ctc-model-dir $CTC --reference-model base --device $DEV --out $O/per.json > $RUNDIR/score_pres.log 2>&1
  $PY $X/bin/reaggregate_recognition.py --per $O/per.json --reference-model base --out $O/recognition.json >> $RUNDIR/score_pres.log 2>&1
  $PY $X/r1_acquisition/preservation.py --results $O/results.json --reference-model base --out $O/preservation.json >> $RUNDIR/score_pres.log 2>&1
  for a in a b c d; do python3 $U/preserve_gate_frozen_copy.py $O $RUNDIR/gate_$a.json $a > $RUNDIR/gate_$a.log 2>&1; done
  wait
  grep -q U7_INLANG_SCORE_DONE $RUNDIR/score_inlang.log || res INCONCLUSIVE "in-language scoring incomplete"
  cp $RUNDIR/inlang_tokens.jsonl $NI/U7F_inlang_tokens.jsonl
  python3 -c "
import json, glob
g = {p.split('gate_')[1][:-5]: json.load(open(p)) for p in glob.glob('$RUNDIR/gate_*.json')}
json.dump({k: {'status': v['status'], 'pooled': v['models'][k].get('pooled_paired_delta'), 'ci95': v['models'][k].get('ci95')} for k, v in g.items()}, open('$NI/U7F_gates.json', 'w'), indent=1)
json.dump({'status': 'COMPLETE', 'gates': {k: v['status'] for k, v in g.items()}, 'gen_s': $T1 - $T0}, open('$RUNDIR/results.json', 'w'), indent=1)"
  ;;
panel)
  OUT=$NI/U7F
  [ -e $OUT.json ] && res PREFLIGHT_FAILED "output exists $OUT.json"
  [ -s $NI/U7F_inlang_tokens.jsonl ] || res PREFLIGHT_FAILED "in-language tokens of the inlang job missing"
  GEN_BUDGET_S=16000 $PY $U/u7_gen.py $ITEMS $RUNDIR/gen_panel $DEV "${MAXI[@]}" "${SYS[@]}" --cond host --cond kab --cond ar --seed 11 \
    --only-roles h1_qk_held,h1_qk,h1_zz --cond-roles ar=h1_qk_held,h1_qk > $RUNDIR/gen_panel.log 2>&1
  grep -q '^DONE' $RUNDIR/gen_panel.log || res INCONCLUSIVE "panel generation incomplete"
  T1=$(date +%s)
  timeout 14000 $S/cpu.sh $S/regression/reuse_h1/h1_score.py $U/items_u7.json $RUNDIR/gen_panel/results.json $RUNDIR/panel_scores.json > $RUNDIR/score_panel.log 2>&1
  grep -q H1_SCORE_DONE $RUNDIR/score_panel.log || res INCONCLUSIVE "panel scoring incomplete"
  GATES=(); for f in $(latest ${TP/F-train/F-eval-inlang})/gate_*.json; do [ -s $f ] && GATES+=(--gates $f); done
  timeout 3600 $S/cpu.sh $U/u7_readout.py full $U/items_u7.json $NI/U7F_inlang_tokens.jsonl $RUNDIR/panel_scores.json $OUT "${GATES[@]}" > $RUNDIR/readout.log 2>&1
  grep -q U7_READOUT_DONE $RUNDIR/readout.log || res INCONCLUSIVE "readout failed"
  python3 -c "
import json
o = json.load(open('$OUT.json'))
json.dump({'status': 'COMPLETE', 'readings': o['readings'], 'gen_s': $T1 - $T0, 'outputs': ['$OUT.txt', '$OUT.json']}, open('$RUNDIR/results.json', 'w'), indent=1, ensure_ascii=False)"
  ;;
*) res PREFLIGHT_FAILED "unknown mode $MODE";;
esac
echo JOB_DONE
