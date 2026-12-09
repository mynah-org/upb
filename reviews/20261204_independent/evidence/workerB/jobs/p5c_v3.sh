#!/bin/bash
# P5c third pass: contrasts built from the single-token inventory (parallel relations: voicing, place, manner),
# cross-relation control, random direction, wrong position, text-rewrite reference; $1 run dir
source "$(dirname "$0")/common.sh"
O=$1/p5c; RUNDIR=$1
preflight_failed() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUNDIR/results.json','w'))"; exit 0; }
timeout 900 $PY $X/p5_composition/feature_steering.py --model-dir $M --pocket-root $P --phoneme-root $R \
  --direction-manifest $D/train.jsonl --eval-manifest $D/eval.jsonl --auto-relations 1 --max-contrasts 2 \
  --n-bins 4006 --layers 6 --alphas 2 --control-layer 6 --max-items 1 --seed 11 --max-frames 60 --device cuda --out $1/preflight > $1/preflight.log 2>&1 || preflight_failed generate
echo PREFLIGHT_OK
$PY $X/p5_composition/feature_steering.py --model-dir $M --pocket-root $P --phoneme-root $R \
  --direction-manifest $D/train.jsonl --eval-manifest $D/eval.jsonl --auto-relations 2 --max-contrasts 8 \
  --n-bins 4006 --layers 4,6,16 --alphas 1,2 --control-layer 6 --max-items 12 --seed 11 --seed 12 --device cuda --out $O | tail -5
score $O base
cp $O/recognition.json $1/results.json
