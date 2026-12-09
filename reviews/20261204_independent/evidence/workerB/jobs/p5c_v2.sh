#!/bin/bash
# P5c second pass: two features (voicing, length), Italian/Portuguese, other-feature control; $1 run dir
source "$(dirname "$0")/common.sh"
O=$1/p5c
$PY $X/p5_composition/feature_steering.py --model-dir $M --pocket-root $P --phoneme-root $R \
  --direction-manifest $D/train.jsonl --eval-manifest $D/eval.jsonl --contrasts $X/examples/steering_contrasts_v2.json \
  --n-bins 4006 --layers 4,6,16 --alphas 1,2 --control-layer 6 --max-items 12 --seed 11 --seed 12 --device cuda --out $O | tail -5
score $O base
cp $O/recognition.json $1/results.json
