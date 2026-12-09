#!/bin/bash
# R1 Beja evaluation: acoustic quantity readout on the held-out speaker + preservation on training languages; $1 = run dir
source "$(dirname "$0")/common.sh"
B=/home/gabriele/fable-upb-staging/run/beja; O=$1/beja
DELTAS=()
PFX=${R1PFX:-R1-beja}; for spec in lora=$PFX-lora:001500 lora500=$PFX-lora:000500 table_only=$PFX-table_only:001500 replay_only=$PFX-replay_only:001500; do
  n=${spec%%=*}; rest=${spec#*=}; d=$(latest ${rest%%:*}); f=$d/train/delta_${rest##*:}.safetensors
  if [ -n "$d" ] && [ -f "$f" ]; then DELTAS+=(--delta "$n=$f"); else echo "SKIPPED MODEL $n (no checkpoint)"; fi
done
RUNDIR=$1
preflight_failed() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUNDIR/results.json','w'))"; exit 0; }
# short CUDA preflight (bounded); on failure the job ends cleanly and the queue continues
timeout 900 $PY $X/r1_beja/generate_beja.py --model-dir $M --pocket-root $P --phoneme-root $R --eval $B/eval.jsonl "${DELTAS[@]:0:2}" \
  --max-items 2 --seed 11 --n-bins 4006 --replay-manifest $D/eval.jsonl --replay-items 4 --device cuda --out $1/preflight > $1/preflight.log 2>&1 || preflight_failed generate
timeout 120 $PY $X/r1_beja/beja_quantity.py --results $1/preflight/results.json --real $B/real_durations.json --eval-speaker beja1238_ZH --out $1/preflight/quantity.json >> $1/preflight.log 2>&1 || preflight_failed readout
echo PREFLIGHT_OK
$PY $X/r1_beja/generate_beja.py --model-dir $M --pocket-root $P --phoneme-root $R --eval $B/eval.jsonl "${DELTAS[@]}" \
  --save-wav 100000 --max-items 150 --seed 11 --seed 12 --n-bins 4006 --replay-manifest $D/eval.jsonl --replay-items 32 --device cuda --out $O | tail -20
$PY $X/r1_beja/beja_quantity.py --results $O/results.json --real $B/real_durations.json --eval-speaker beja1238_ZH --out $O/quantity.json
mkdir -p $O/replay && cp $O/replay_results.json $O/replay/results.json && ln -s ../wav $O/replay/wav
score $O/replay base
cp $O/quantity.json $1/results.json
