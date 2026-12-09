#!/bin/bash
# contrastive guidance on a holdout encoder; $1 run dir, $2 held-out phone, $3 neighbour, $4 encoder queue id; env DATA, ITEMS, LANGS, GAMMAS ("1 3"), CTRL ("3"), DEV
source "$(dirname "$0")/common.sh"
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed
ENC=${ENCDIR:-$(latest $4)}; O=$1/cpe
G=(); for g in ${GAMMAS:-1 3}; do G+=(--gamma $g); done; for g in ${CTRL:-3}; do G+=(--control-gamma $g); done
$PY $X/p6_guidance/eval_cpe_contrastive.py --model-dir $M --pocket-root $P --phoneme-root $R --cpe-package $N/exp2_contextual_factorized_encoder \
  --cfg-package $N/exp1_contrastive_cfg_and_onpolicy --encoder $ENC --eval-manifest ${DATA}/${SPLIT:-test}.jsonl --holdout "$2" --neighbour "$3" \
  --languages "${LANGS:-}" --max-items ${ITEMS:-60} "${G[@]}" ${EXTRA:-} --seed 11 --seed 12 --n-bins 4006 --device ${DEV:-cuda} --out $O | tail -12
score $O ${REF:-teacher}
cp $O/recognition.json $1/results.json
