#!/usr/bin/env bash
set -euo pipefail
RUNDIR=${1:?run directory}
ARM=${2:?B or C}
STEPS=${3:-8000}
case "$ARM" in
  B) REPRESENTATION=contextual_atomic_only ;;
  C) REPRESENTATION=contextual_factorized ;;
  *) echo "unknown arm: $ARM" >&2; exit 2 ;;
esac
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
mkdir -p "$RUNDIR"
SCRIPT=/home/gabriele/fable-upb-staging/regression/upb_native/train_upb_native.py
MODEL=/home/gabriele/fable-upb-staging/regression/upb_native/english24l
POCKET=/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts
DATA=/home/gabriele/fable-upb-staging/data/mls23clean
sha256sum "$SCRIPT" "$MODEL/model.yaml" "$MODEL/model.safetensors" "$MODEL/tokenizer.json" \
  "$DATA/train.jsonl" "$DATA/dev.jsonl" "$DATA/test.jsonl" > "$RUNDIR/source_hashes.sha256"
stit capabilities --format json > "$RUNDIR/stit_capabilities.json" 2>&1 || true
exec /home/gabriele/mynah-s2s/.venv-v2/bin/python "$SCRIPT" \
  --arm "$REPRESENTATION" \
  --model-dir "$MODEL" --pocket-root "$POCKET" \
  --train-manifest "$DATA/train.jsonl" --dev-manifest "$DATA/dev.jsonl" \
  --host-manifest "$DATA/test.jsonl" --host-languages rw \
  --languages en,it,hi,xh,yo,sw,cs \
  --out "$RUNDIR/train" --steps "$STEPS" --batch-size 8 \
  --lr-backbone 1e-5 --lr-encoder 5e-4 --warmup 200 \
  --eval-every 500 --save-every 250,500,1000,2000,4000,6000,8000 \
  --feature-version 2 --seed 20261205 --eval-seed 424242 --device cuda
