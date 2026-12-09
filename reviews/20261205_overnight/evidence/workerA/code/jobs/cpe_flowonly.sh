#!/bin/bash
# Track B7b: encoder-only adaptation on the UNMODIFIED backbone with the flow loss on real audio (no teacher terms);
# $1 run dir, $2 manifest dir, $3 steps. The released encoder and backbone are only read.
source "$(dirname "$0")/common.sh"
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
$PY $N/bin/train_cpe_distill.py --arm contextual_factorized --model-dir $M --pocket-root $P --train-manifest $2/train.jsonl --dev-manifest $2/dev.jsonl \
  --out $1 --holdout-segments "" --stress-mode attach --d-enc 256 --lang-dropout 0.4 --distill-layers 4,12 --w-z 0 --w-layers 0 \
  --w-flow 1.0 --w-eos 0.1 --steps ${3:-800} --batch-size 8 --lr-cpe ${LR:-1e-4} --warmup 50 --eval-every 200 --max-seconds 20.0 \
  --prompt-seconds 5.0 --seed 20261201 --eval-seed 424242 --feature-version 1 --init-from /home/gabriele/fable-upb-staging/checkpoints/20261201/bundles/UPB-23-seed1 --device cuda | tail -5
