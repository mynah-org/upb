#!/bin/bash
# self-rollouts of a holdout encoder on training-split texts with the target phone; $1 run dir, $2 phone, $3 neighbour, $4 encoder queue id, $5 other held-out phones (comma)
# env GAMMAS (default "3"), SRCNAME
source "$(dirname "$0")/common.sh"
SRC=/home/gabriele/fable-upb-staging/data/${SRCNAME:-roll_src_$2}
if [ ! -f $SRC/test.jsonl ]; then
  /home/gabriele/fable-upb-staging/cpu.sh $X/p6_guidance/prep_rollout_source.py --manifest /home/gabriele/fable-upb-staging/data/mls23/train.jsonl \
    --target "$2" --exclude "$5" --out $SRC | tail -2
fi
DATA=$SRC ITEMS=4000 GAMMAS="${GAMMAS:-3}" CTRL="-1" EXTRA=--no-teacher REF=enc bash "$(dirname "$0")/cpe_contrast.sh" "$1" "$2" "$3" "$4"
