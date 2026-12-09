#!/bin/bash
# Recombination without training: phones the model has no token for (Tamil ɭ, ɻ) from a known phone plus the retroflex
# direction of other pairs; items are real sentences that contain the target, so real speech calibrates the recogniser. $1 run dir
source "$(dirname "$0")/common.sh"
B=/home/gabriele/fable-upb-staging/run/ta; O=$1/p5c; RUNDIR=$1
preflight_failed() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUNDIR/results.json','w'))"; exit 0; }
timeout 900 $PY $X/p5_composition/feature_steering.py --model-dir $M --pocket-root $P --phoneme-root $R \
  --direction-manifest $B/ta_train.jsonl --eval-manifest $B/ta_eval.jsonl --contrasts $B/steering_ta.json --direction-rows 120 --min-type-tokens 10 \
  --n-bins 4006 --layers 6 --alphas 2 --control-layer 6 --max-items 1 --seed 11 --max-frames 60 --device cuda --out $1/preflight > $1/preflight.log 2>&1 || preflight_failed generate
echo PREFLIGHT_OK
$PY $X/p5_composition/feature_steering.py --model-dir $M --pocket-root $P --phoneme-root $R \
  --direction-manifest $B/ta_train.jsonl --eval-manifest $B/ta_eval.jsonl --contrasts $B/steering_ta.json --direction-rows 500 \
  --n-bins 4006 --layers 4,6,16 --alphas 1,2,3 --control-layer 6 --max-items 24 --seed 11 --seed 12 --device cuda --out $O | tail -5
score $O base
cp $O/recognition.json $1/results.json
