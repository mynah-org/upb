#!/bin/bash
# free-running held-out test of the three R3 CPE arms; $1 = run dir
source "$(dirname "$0")/common.sh"
O=$1/cpe
$PY $X/p5_composition/eval_cpe_heldout.py --model-dir $M --pocket-root $P --phoneme-root $R \
  --cpe-package /home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder \
  --arm factorized=$(latest R3-neon-exp2-contextual_factorized) \
  --arm atomic=$(latest R3-neon-exp2-contextual_atomic_only) \
  --arm shuffled=$(latest R3-neon-exp2-contextual_shuffled_features) \
  --train-manifest $D/train.jsonl --eval-manifest $D/test.jsonl --eval-manifest $D/eval.jsonl \
  --max-items 48 --seed 11 --seed 12 --n-bins 4006 --device cuda --out $O | tail -25
score $O teacher
cp $O/results.json $1/results.json
