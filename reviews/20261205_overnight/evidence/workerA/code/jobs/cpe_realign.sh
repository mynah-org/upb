#!/bin/bash
# Track B5b: continue the RELEASED encoder by distillation against a given teacher backbone (env MODEL = model dir);
# $1 run dir, $2 training manifest dir (train.jsonl, dev.jsonl), $3 steps, $4 seed. The released encoder is only read.
source "$(dirname "$0")/common.sh"
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
$PY $N/bin/train_cpe_distill.py --arm contextual_factorized --model-dir ${MODEL:-$M} --pocket-root $P --train-manifest $2/${TRAIN:-train}.jsonl --dev-manifest $2/dev.jsonl \
  --out $1 --holdout-segments "" --stress-mode attach --d-enc 256 --lang-dropout 0.4 --distill-layers 4,12 --w-z 1.0 --w-layers 0.5 \
  --w-flow 0.25 --w-eos 0.1 --steps ${3:-800} --batch-size 8 --lr-cpe ${LR:-3e-4} --warmup 100 --eval-every 200 --max-seconds 20.0 \
  --prompt-seconds 5.0 --seed ${4:-20261201} --eval-seed 424242 --feature-version 1 --init-from /home/gabriele/fable-upb-staging/checkpoints/20261201/bundles/UPB-23-seed1 --device ${DEVICE:-cuda} | tail -5
