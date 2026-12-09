#!/bin/bash
# B20-on-A evaluation, GPU stage (PREREG regression/weekend_dgx1/b20/PREREG_B20A.md). usage: b20_eval.sh RUNDIR
# b20_access.py: B11 backbone (Mixed23 + B11 lora4000 delta, sha-verified copy from worker B) x {table, released S1 (upb),
# realign_ta (B20A-enc-ta), realign_replay (B20A-enc-ctl)}, ta3_x held-out items (MAXR per role), seeds 11 12.
# preservation.py (voice_cos vs the real recordings) on the same records; then CPU probe scoring + readout detached (b20_score.sh).
# smoke hooks: DEVICE=cpu MAXR=N B20_NODETACH=1 B20_OUT=prefix B20_ENC="name=dir ..."
set +e
RUNDIR=$1
source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh
RUNS=$E/worker-runtime/dgx1/runs; W=$S/regression/weekend_dgx1/b20; DEV=${DEVICE:-cuda}; T0=$(date +%s); mkdir -p $RUNDIR
last() { { ls -d $RUNS/$1-2* 2>/dev/null || true; } | sort | tail -1; }
for f in $W/PREREG_B20A.md $W/b20_access.py $W/b20_an.py $W/b20_score.sh $S/checkpoints/weekend_b20/B11_lora4000/delta_004000.safetensors; do [ -s $f ] || res PREFLIGHT_FAILED "missing $f"; done
if [ -n "${B20_ENC:-}" ]; then ENC="$B20_ENC"; else
  ENC=""
  for spec in realign_ta=B20A-enc-ta realign_replay=B20A-enc-ctl-r; do n=${spec%%=*}; d=$(last ${spec#*=})
    ok=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('status'))" "$d/results.json" 2>/dev/null)
    if [ -n "$d" ] && [ -s "$d/cpe_checkpoint.safetensors" ] && [ "$ok" = COMPLETE ]; then ENC="$ENC $n=$d"; else echo "SKIPPED encoder $n (status $ok)"; fi; done
fi
export BACKBONE=$S/checkpoints/weekend_b20/B11_lora4000/delta_004000.safetensors ENCODERS="$ENC" SEEDS=11,12 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
echo "backbone $BACKBONE encoders:$ENC" | tee $RUNDIR/systems.txt
SEEDS=11 timeout 1200 $PY $W/b20_access.py $RUNDIR/preflight $DEV 1 > $RUNDIR/preflight.log 2>&1 || res PREFLIGHT_FAILED "generation preflight"
grep -q "^DONE" $RUNDIR/preflight.log || res PREFLIGHT_FAILED "generation preflight incomplete"
echo PREFLIGHT_OK
$PY $W/b20_access.py $RUNDIR/gen $DEV ${MAXR:-40} > $RUNDIR/gen.log 2>&1
grep -q "^DONE" $RUNDIR/gen.log || res INCONCLUSIVE "generation failed (gen.log)"
$PY $X/r1_acquisition/preservation.py --results $RUNDIR/gen/results.json --reference-model b11+table --out $RUNDIR/gen/preservation.json > $RUNDIR/voice.log 2>&1 || echo "voice check failed (voice.log)"
T1=$(date +%s)
python3 -c "
import json
json.dump({'status': 'COMPLETE', 'stage': 'gpu', 'encoders': '$ENC'.split(), 'gpu_stage_s': $T1 - $T0,
           'note': 'CPU probe scoring + readout detached (b20_score.sh); verdict in regression/weekend_dgx1/b20/B20A.{txt,json}'}, open('$RUNDIR/results.json', 'w'), indent=1)"
if [ -z "${B20_NODETACH:-}" ]; then
  setsid nohup bash $W/b20_score.sh $RUNDIR ${B20_OUT:-$W/B20A} > $RUNDIR/score_detached.log 2>&1 < /dev/null &
else
  bash $W/b20_score.sh $RUNDIR ${B20_OUT:-$W/B20A} > $RUNDIR/score_detached.log 2>&1
fi
cat $RUNDIR/results.json; echo JOB_DONE
