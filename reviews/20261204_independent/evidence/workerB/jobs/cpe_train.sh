#!/bin/bash
# one CPE distillation arm; $1 run dir (results.json is written there by the trainer), $2 arm, $3 held-out segment, $4 seed
source "$(dirname "$0")/common.sh"
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
$PY $N/bin/train_cpe_distill.py --arm $2 --model-dir $M --pocket-root $P --train-manifest ${DATA:-$D}/train.jsonl --dev-manifest ${DATA:-$D}/dev.jsonl \
  --out $1 --holdout-segments "$3" --stress-mode attach --d-enc 256 --lang-dropout 0.4 --distill-layers 4,12 --w-z 1.0 --w-layers 0.5 \
  --w-flow 0.25 --w-eos 0.1 --steps ${STEPS:-1500} --batch-size 8 --lr-cpe 5e-4 --warmup 100 --eval-every 250 --max-seconds 20.0 \
  --prompt-seconds 5.0 --seed ${4:-20261201} --eval-seed 424242 --feature-version ${FEATV:-1} --device cuda | tail -5
