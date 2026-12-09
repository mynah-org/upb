#!/bin/bash
# UPB-23 (two seeds) vs teacher on every test row of the 23 languages with pre-processed prompts (speech window + safe gain), two generation seeds; $1 run dir
source "$(dirname "$0")/common.sh"
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
S1=/home/gabriele/fable-upb-staging/run/enc23/C3-cpe23-full-factorized-20261201T143253Z/enc; S2=$(latest C3-cpe23-full-factorized-seed2)/enc
DATA=/home/gabriele/fable-upb-staging/data/mls23prompt/proc
$PY $X/p5_composition/eval_cpe_heldout.py --model-dir $M --pocket-root $P --phoneme-root $R --cpe-package $N --arm upb23_s1=$S1 --arm upb23_s2=$S2 \
  --holdout k --neighbour t --probe --allow-shared-readers --train-manifest $DATA/train.jsonl --eval-manifest $DATA/test.jsonl \
  --max-items 690 --seed 11 --seed 12 --n-bins 4006 --device cuda --out $1/retention | tail -6
score $1/retention teacher
cp $1/retention/recognition.json $1/results.json
