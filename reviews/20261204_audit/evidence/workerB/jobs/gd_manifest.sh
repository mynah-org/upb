#!/bin/bash
# build distillation manifests from a rollout run; $1 run dir, $2 rollout queue id, $3 rollout phone, $4 phones excluded from replay (comma); env REPLAYSET (mls23), MODELS (enc), SRCNAME
source "$(dirname "$0")/common.sh"
ROLL=$(latest $2)/cpe; SRC=/home/gabriele/fable-upb-staging/data/${SRCNAME:-roll_src_$3}
$PY $X/p6_guidance/build_distill_manifests.py --rollouts $ROLL --source $SRC/test.jsonl --models "${MODELS:-enc}" \
  --replay-manifest /home/gabriele/fable-upb-staging/data/${REPLAYSET:-mls23}/train.jsonl --replay-exclude "$4" --replay-rows ${REPLAY:-600} --out $1/manifests | tail -1
cp $1/manifests/stats.json $1/results.json
