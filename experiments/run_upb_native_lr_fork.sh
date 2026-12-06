#!/usr/bin/env bash
set -euo pipefail

RUNDIR=${1:?output run directory}
LANE=${2:?dgx1 or dgx2}
ARM=${3:?B or C}
PARENT_STEP=${4:-2000}
LR_BACKBONE=${5:-2.5e-6}
LR_ENCODER=${6:-1.25e-4}
STEPS=${7:-4000}
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
STAGE=/home/gabriele/fable-upb-staging
SCRIPT=/home/gabriele/fable-upb-staging/regression/upb_native/train_upb_native.py
MODEL=/home/gabriele/fable-upb-staging/regression/upb_native/english24l
POCKET=$REMOTE/upb-pocket-tts
DATA=/home/gabriele/fable-upb-staging/data/mls23clean
PYTHON=/home/gabriele/mynah-s2s/.venv-v2/bin/python

case "$ARM" in
  B) REPRESENTATION=contextual_atomic_only; TRAIN_ID=UPB-NATIVE-B-OVERNIGHT-R1-20261205T220345Z ;;
  C) REPRESENTATION=contextual_factorized; TRAIN_ID=UPB-NATIVE-C-OVERNIGHT-R1-20261205T220341Z ;;
  *) echo "unknown arm: $ARM" >&2; exit 2 ;;
esac
PARENT="$REMOTE/worker-runtime/$LANE/runs/$TRAIN_ID/train/checkpoint_$(printf '%06d' "$PARENT_STEP").pt"

mkdir -p "$RUNDIR"
test -s "$PARENT"
test -s "$SCRIPT"
sha256sum "$SCRIPT" "$MODEL/model.yaml" "$MODEL/model.safetensors" "$MODEL/tokenizer.json" \
  "$DATA/train.jsonl" "$DATA/dev.jsonl" "$DATA/test.jsonl" "$PARENT" > "$RUNDIR/source_hashes.sha256"
printf '{"parent":"%s","parent_step":%s,"lr_backbone":%s,"lr_encoder":%s,"steps":%s}\n' \
  "$PARENT" "$PARENT_STEP" "$LR_BACKBONE" "$LR_ENCODER" "$STEPS" > "$RUNDIR/fork.json"
exec "$PYTHON" "$SCRIPT" \
  --arm "$REPRESENTATION" \
  --model-dir "$MODEL" --pocket-root "$POCKET" \
  --train-manifest "$DATA/train.jsonl" --dev-manifest "$DATA/dev.jsonl" \
  --host-manifest "$DATA/test.jsonl" --host-languages rw \
  --languages en,it,hi,xh,yo,sw,cs \
  --out "$RUNDIR/train" --steps "$STEPS" --batch-size 8 \
  --lr-backbone "$LR_BACKBONE" --lr-encoder "$LR_ENCODER" --warmup 200 \
  --eval-every 500 --save-every 250,500,1000,2000,3000,4000 \
  --feature-version 2 --seed 20261206 --eval-seed 424242 --device cuda \
  --init-from "$PARENT"
