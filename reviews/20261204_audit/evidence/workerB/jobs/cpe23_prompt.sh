#!/bin/bash
# serving-side prompt preprocessing at scale: teacher + UPB-23 (two seeds) on all test rows, prompt as served vs speech window + gain; $1 run dir
source "$(dirname "$0")/common.sh"
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
S1=/home/gabriele/fable-upb-staging/run/enc23/C3-cpe23-full-factorized-20261201T143253Z/enc; S2=$(latest C3-cpe23-full-factorized-seed2)/enc
for v in raw proc; do
DATA=/home/gabriele/fable-upb-staging/data/mls23prompt/$v
$PY $X/p5_composition/eval_cpe_heldout.py --model-dir $M --pocket-root $P --phoneme-root $R --cpe-package $N --arm upb23_s1=$S1 --arm upb23_s2=$S2 \
  --holdout k --neighbour t --probe --allow-shared-readers --train-manifest $DATA/train.jsonl --eval-manifest $DATA/test.jsonl \
  --max-items 184 --seed 11 --n-bins 4006 --device cuda --out $1/$v | tail -6
score $1/$v teacher
done
cp $1/proc/recognition.json $1/results.json
