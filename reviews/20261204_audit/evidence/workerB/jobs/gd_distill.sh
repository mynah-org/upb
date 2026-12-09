#!/bin/bash
# guidance distillation into the encoder: z target = z0 + gamma * (z0 - z0[neg text]) from the frozen initial encoder, on unselected self-rollouts + replay.
# $1 run dir, $2 gamma, $3 pair "POS,NEG", $4 manifest queue id (a roll_distill run; its manifests/$ARM/train.jsonl is reused), $5 encoder queue id, $6 phones still held out
# env ARM (random), STEPS, LR, WFLOW, WEOS, WGUIDE, INITDIR, MAN, DEV, EXTRA
source "$(dirname "$0")/common.sh"
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
D23=/home/gabriele/fable-upb-staging/data/mls23; MAN=${MAN:-$(latest $4)/manifests/${ARM:-random}/train.jsonl}
UPB_TRIM_SILENCE=0.10,0.15 ${PYRUN:-$PY} $N/bin/train_cpe_distill.py --arm contextual_factorized --init-from ${INITDIR:-$(latest $5)} --model-dir $M --pocket-root $P \
  --train-manifest $MAN --dev-manifest $D23/dev.jsonl --out $1 --holdout-segments "$6" --stress-mode attach --d-enc 256 \
  --lang-dropout 0.4 --distill-layers 4,12 --w-z 0 --w-layers 0 --w-flow ${WFLOW:-0.25} --w-eos ${WEOS:-0.1} --guide-gamma $2 --guide-pair "$3" --w-guide ${WGUIDE:-1.0} \
  --steps ${STEPS:-800} --batch-size 8 --lr-cpe ${LR:-3e-4} --warmup 50 --eval-every 400 --max-seconds 20.0 --prompt-seconds 5.0 --seed 20261201 --eval-seed 424242 --device ${DEV:-cuda} ${EXTRA:-} | tail -5
