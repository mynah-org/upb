#!/bin/bash
# A20 evaluation, GPU stage (PREREG regression/weekend_dgx1/a20/PREREG_A20.md). usage: a20_eval.sh RUNDIR
# 1 access: a20_access.py (kab_access.py + env backbones + alias-free prompts), 100 items per role (seen / novel / twin), seed 11:
#     held = Mixed23 + A20-train-held delta: table, upb (released encoder = floor), fac (HO realigned), shuf (shuffled control)
#     ceil = Mixed23 + A20-train-ceiling delta: table, facc (ceiling realigned)
# 2 preservation: u7_gen eval_replay (120 x seeds 11 12) base / held / ceil table path, recognition + preservation + frozen gate
# then CPU probe scoring + readout (a20_score.sh) detached. smoke hooks: DEVICE=cpu NITEMS=N MAX_FRAMES=N A20_NODETACH=1 A20_OUT
set +e
RUNDIR=$1
source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh
RUNS=$E/worker-runtime/dgx1/runs; [ -n "${A20_RUNS:-}" ] && RUNS=$A20_RUNS
W=$S/regression/weekend_dgx1/a20; DEV=${DEVICE:-cuda}; T0=$(date +%s); export JOB_T0=$T0; mkdir -p $RUNDIR
last() { { ls -d $RUNS/$1-2* 2>/dev/null || true; } | sort | tail -1; }
for f in $W/PREREG_A20.md $W/a20_access.py $W/a20_an.py $W/a20_score.sh; do [ -s $f ] || res PREFLIGHT_FAILED "missing $f"; done
DH=$(last A20-train-held)/train/delta_001500.safetensors; DC=$(last A20-train-ceiling)/train/delta_001500.safetensors
[ -s $DH ] && [ -s $DC ] || res PREFLIGHT_FAILED "backbone delta missing"
ENC=""; IFH="table,upb"; IFC="table"; SKIP=""
for spec in fac=A20-enc-ho shuf=A20-enc-sh facc=A20-enc-ceil; do n=${spec%%=*}; d=$(last ${spec#*=})
  ok=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('status'))" "$d/results.json" 2>/dev/null)
  if [ -n "$d" ] && [ -s "$d/cpe_checkpoint.safetensors" ] && [ "$ok" = COMPLETE ]; then ENC="$ENC $n=$d"; [ $n = facc ] && IFC="$IFC,$n" || IFH="$IFH,$n"
  else SKIP="$SKIP $n"; echo "SKIPPED encoder $n (status $ok)"; fi; done
export BACKBONES="held=$DH ceil=$DC" ENCODERS="$ENC" IFACES="held=$IFH ceil=$IFC" OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
echo "backbones $BACKBONES"; echo "encoders$ENC ifaces $IFACES skipped:$SKIP" | tee $RUNDIR/systems.txt
sha256sum $DH $DC | cut -c1-16 >> $RUNDIR/systems.txt
MAX_FRAMES=40 timeout 900 $PY $W/a20_access.py $RUNDIR/preflight $DEV 1 > $RUNDIR/preflight.log 2>&1 || res PREFLIGHT_FAILED "generation preflight"
grep -q "^DONE" $RUNDIR/preflight.log || res PREFLIGHT_FAILED "generation preflight incomplete"
echo PREFLIGHT_OK
$PY $W/a20_access.py $RUNDIR/gen $DEV ${NITEMS:-100} > $RUNDIR/gen.log 2>&1
grep -q "^DONE" $RUNDIR/gen.log || res INCONCLUSIVE "access generation failed"
NI=(); [ -n "${NITEMS:-}" ] && NI=(--max-items $NITEMS)
GEN_BUDGET_S=5400 $PY $U/u7_gen.py $U/eval_items.json $RUNDIR/gen_pres $DEV "${NI[@]}" --system base=base --system held=$DH --system ceil=$DC --cond host --seed 11 --seed 12 --only-roles eval_replay > $RUNDIR/gen_pres.log 2>&1
grep -q '^DONE' $RUNDIR/gen_pres.log || res INCONCLUSIVE "preservation generation failed"
O=$RUNDIR/gen_pres
$PY $X/bin/score_recognition.py --results $O/results.json --ctc-model-dir $CTC --reference-model base --device $DEV --out $O/per.json > $RUNDIR/score_pres.log 2>&1
$PY $X/bin/reaggregate_recognition.py --per $O/per.json --reference-model base --out $O/recognition.json >> $RUNDIR/score_pres.log 2>&1
$PY $X/r1_acquisition/preservation.py --results $O/results.json --reference-model base --out $O/preservation.json >> $RUNDIR/score_pres.log 2>&1
for a in held ceil; do python3 $U/preserve_gate_frozen_copy.py $O $RUNDIR/gate_$a.json $a > $RUNDIR/gate_$a.log 2>&1; done
T1=$(date +%s)
python3 -c "
import json, glob
g = {p.split('gate_')[1][:-5]: json.load(open(p)).get('status') for p in glob.glob('$RUNDIR/gate_*.json')}
json.dump({'status': 'COMPLETE', 'stage': 'gpu', 'gates': g, 'skipped_encoders': '$SKIP'.split(), 'gpu_stage_s': $T1 - $T0,
           'note': 'CPU probe scoring + readout detached (a20_score.sh); verdict in regression/weekend_dgx1/a20/A20.{txt,json}'}, open('$RUNDIR/results.json', 'w'), indent=1)"
if [ -z "${A20_NODETACH:-}" ]; then
  setsid nohup bash $W/a20_score.sh $RUNDIR $W/A20 > $RUNDIR/score_detached.log 2>&1 < /dev/null &
else
  bash $W/a20_score.sh $RUNDIR ${A20_OUT:-$W/A20} ${A20_MAXI:-} > $RUNDIR/score_detached.log 2>&1
fi
cat $RUNDIR/results.json; echo JOB_DONE
