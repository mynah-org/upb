#!/bin/bash
# selected-rollout distillation into the encoder; $1 run dir, $2 arm (selected|random|replay), $3 rollout queue id, $4 encoder queue id, $5 phones still held out (comma), $6 rollout phone
# env MODELS (rollout conditions usable, default enc), STEPS, LR, SRCNAME
source "$(dirname "$0")/common.sh"
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
D23=/home/gabriele/fable-upb-staging/data/mls23; ROLL=$(latest $3)/cpe; SRC=/home/gabriele/fable-upb-staging/data/${SRCNAME:-roll_src_$6}
$PY $X/p6_guidance/build_distill_manifests.py --rollouts $ROLL --source $SRC/test.jsonl --models "${MODELS:-enc}" \
  --replay-manifest $D23/train.jsonl --replay-exclude "$5,$6" --replay-rows ${REPLAY:-600} --out $1/manifests | tail -1
UPB_TRIM_SILENCE=0.10,0.15 $PY $N/bin/train_cpe_distill.py --arm contextual_factorized --init-from ${INITDIR:-$(latest $4)} --model-dir $M --pocket-root $P \
  --train-manifest $1/manifests/$2/train.jsonl --dev-manifest $D23/dev.jsonl --out $1 --holdout-segments "$5" --stress-mode attach --d-enc 256 \
  --lang-dropout 0.4 --distill-layers 4,12 --w-z 0 --w-layers 0 --w-flow 1.0 --w-eos 0.1 --steps ${STEPS:-600} --batch-size 8 \
  --lr-cpe ${LR:-1e-4} --warmup 50 --eval-every 300 --max-seconds 20.0 --prompt-seconds 5.0 --seed 20261201 --eval-seed 424242 --device ${DEV:-cuda} ${EXTRA:-} | tail -5
