#!/bin/bash
# A31 evaluation (pool vs matched identity), GPU stage = a31f_eval.sh with systems a = identity arm (A31-train-i), b = pool arm
# (A31-train-p), generated through a31_gen.py (= u7_gen.py + the summary module, env A31_VS); base re-used from A10-eval.
# (derived from: A31F evaluation, GPU stage = a10_eval.sh with ONE new system d = the A31F voice-drop arm (latest TRAIN_PREFIX-b run), generated
# on the same panels / seeds / code; base, a, b, c are re-used from the A10-eval run (same items, seeds, code; merged at readout).
# Preservation generates base + d (frozen gate needs base in the same run). PREREG regression/weekend_dgx1/a31f/PREREG_A31F.md.
# usage: a31f_eval.sh RUNDIR TRAIN_PREFIX STEP
# 1 gen_s2   : U7S2 native panel (kab2_q, kab2_kctx, kab2_k), seeds 11 12
# 2 gen_h11 / gen_h12 : strict held-out host-voice q|k panel (eval_items role h1_qk_held), seed 11 / seed 12
# 3 gen_pres : eval_replay 120 rows, seeds 11 12; recognition scoring on GPU + preservation + frozen gate per arm
# Then the CPU scoring + readout (a10_score.sh) is detached via setsid/cpu.sh so the GPU lane is released.
# smoke hooks: U7_DEVICE=cpu U7_MAXI=N MAX_FRAMES=N A10_NODETACH=1
set +e
RUNDIR=$1; TP=$2; STEP=$3
source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh
RUNS=$E/worker-runtime/dgx1/runs; [ -n "${A10_RUNS:-}" ] && RUNS=$A10_RUNS
W=$S/regression/weekend_dgx1/a10; CB=$W/u7code_from_B; W31=$S/regression/weekend_dgx1/a31; G=$W31/a31_gen.py
T0=$(date +%s); export JOB_T0=$T0; mkdir -p $RUNDIR
DEV=${U7_DEVICE:-cuda}; MAXI=(); [ -n "${U7_MAXI:-}" ] && MAXI=(--max-items $U7_MAXI)
for f in $W31/PREREG_A31.md $CB/u7s2_items.json $U/eval_items.json $U/items_u7.json $W31/a31_readout.py $W31/a31_score.sh; do [ -s $f ] || res PREFLIGHT_FAILED "missing $f"; done
(cd $CB && grep u7s2_items.json U7S2_FROZEN_sha256.txt | sed 's#regression/u7_redundancy/##' | sha256sum -c --quiet) > $RUNDIR/sha_check.log 2>&1 || res PREFLIGHT_FAILED "u7s2 items sha mismatch"
di=$( { ls -d $RUNS/$TP-i-2* 2>/dev/null || true; } | sort | tail -1); dp=$( { ls -d $RUNS/$TP-p-2* 2>/dev/null || true; } | sort | tail -1)
fi=$di/train/delta_001500.safetensors; fp=$dp/train/delta_001500.safetensors; vi=$di/train/voice_summary_001500.safetensors; vp=$dp/train/voice_summary_001500.safetensors
for f in $fi $fp $vi $vp; do [ -s $f ] || res PREFLIGHT_FAILED "missing $f"; done
export A31_VS="a=$vi,b=$vp"
SYS=(--system a=$fi --system b=$fp); PSYS=(--system base=base --system a=$fi --system b=$fp)
sha256sum $fi $fp $vi $vp | cut -c1-16
printf '%s\n' "${SYS[@]}" > $RUNDIR/systems.txt
MAX_FRAMES=${MAX_FRAMES:-60} timeout 900 $PY $G $CB/u7s2_items.json $RUNDIR/preflight $DEV "${SYS[@]}" --cond host --seed 11 --max-items 1 --only-roles kab2_q > $RUNDIR/preflight.log 2>&1 || res PREFLIGHT_FAILED "generation preflight (preflight.log)"
grep -q '^DONE' $RUNDIR/preflight.log || res PREFLIGHT_FAILED "generation preflight incomplete"
echo PREFLIGHT_OK
GEN_BUDGET_S=${GEN_BUDGET_S:-7200} $PY $G $CB/u7s2_items.json $RUNDIR/gen_s2 $DEV "${MAXI[@]}" "${SYS[@]}" --cond host --seed 11 --seed 12 --only-roles kab2_q,kab2_kctx,kab2_k > $RUNDIR/gen_s2.log 2>&1
grep -q '^DONE' $RUNDIR/gen_s2.log || res INCONCLUSIVE "U7S2 generation crashed"
for sd in 11 12; do
  GEN_BUDGET_S=${GEN_BUDGET_S:-7200} $PY $G $U/eval_items.json $RUNDIR/gen_h$sd $DEV "${MAXI[@]}" "${SYS[@]}" --cond host --seed $sd --only-roles h1_qk_held > $RUNDIR/gen_h$sd.log 2>&1
  grep -q '^DONE' $RUNDIR/gen_h$sd.log || res INCONCLUSIVE "host panel generation seed $sd crashed"
done
GEN_BUDGET_S=${GEN_BUDGET_S:-7200} $PY $G $U/eval_items.json $RUNDIR/gen_pres $DEV "${MAXI[@]}" "${PSYS[@]}" --cond host --seed 11 --seed 12 --only-roles eval_replay > $RUNDIR/gen_pres.log 2>&1
grep -q '^DONE' $RUNDIR/gen_pres.log || res INCONCLUSIVE "preservation generation crashed"
O=$RUNDIR/gen_pres
$PY $X/bin/score_recognition.py --results $O/results.json --ctc-model-dir $CTC --reference-model base --device $DEV --out $O/per.json > $RUNDIR/score_pres.log 2>&1
$PY $X/bin/reaggregate_recognition.py --per $O/per.json --reference-model base --out $O/recognition.json >> $RUNDIR/score_pres.log 2>&1
$PY $X/r1_acquisition/preservation.py --results $O/results.json --reference-model base --out $O/preservation.json >> $RUNDIR/score_pres.log 2>&1
for a in a b; do python3 $U/preserve_gate_frozen_copy.py $O $RUNDIR/gate_$a.json $a > $RUNDIR/gate_$a.log 2>&1; done
T1=$(date +%s)
GST=$(python3 -c "import json;print(','.join(json.load(open('$RUNDIR/'+g+'/results.json'))['status'] for g in ('gen_s2','gen_h11','gen_h12','gen_pres')))")
python3 -c "
import json, glob
g = {p.split('gate_')[1][:-5]: json.load(open(p)).get('status') for p in glob.glob('$RUNDIR/gate_*.json')}
json.dump({'status': 'COMPLETE', 'stage': 'gpu', 'generation_status': '$GST', 'gates': g, 'gpu_stage_s': $T1 - $T0,
           'note': 'CPU scoring + readout detached (a10_score.sh); verdict in regression/weekend_dgx1/a31/A31.{txt,json}'}, open('$RUNDIR/results.json', 'w'), indent=1)"
if [ -z "${A10_NODETACH:-}" ]; then
  setsid nohup bash $W31/a31_score.sh $RUNDIR ${A31_OUT:-$W31/A31} > $RUNDIR/score_detached.log 2>&1 < /dev/null &
else
  bash $W31/a31f_score.sh $RUNDIR ${A10_OUT:-$W31/A31} > $RUNDIR/score_detached.log 2>&1
fi
cat $RUNDIR/results.json; echo JOB_DONE
