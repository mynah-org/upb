#!/bin/bash
# held-out free-running test for arbitrary arms; $1 run dir, $2 held-out phone, $3 neighbour, then NAME=QUEUE_ID or NAME=/absolute/encoder/dir ...
source "$(dirname "$0")/common.sh"
RUN=$1; O=$1/cpe; H=$2; NB=$3; shift 3
ARMS=(); for a in "$@"; do v=${a#*=}; if [ "${v:0:1}" = "/" ]; then d=$v; else d=$(latest $v); fi; if [ -n "$d" ] && [ -f "$d/cpe_checkpoint.safetensors" ]; then ARMS+=(--arm "${a%%=*}=$d"); else echo "SKIPPED ARM $a (no checkpoint)"; fi; done
$PY $X/p5_composition/eval_cpe_heldout.py --model-dir ${MODEL:-$M} --pocket-root $P --phoneme-root $R \
  --cpe-package /home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder \
  "${ARMS[@]}" --holdout "$H" --neighbour "$NB" --train-manifest ${DATA:-$D}/train.jsonl --eval-manifest ${DATA:-$D}/test.jsonl $( [ -z "${DATA:-}" ] && echo --eval-manifest $D/eval.jsonl ) \
  --max-items ${ITEMS:-48} ${EXTRA:-} --seed 11 --seed 12 --n-bins 4006 --device cuda --out $O | tail -25
score $O teacher
cp $O/recognition.json $RUN/results.json
