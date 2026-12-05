#!/usr/bin/env bash
set -euo pipefail
ARM=${1:?arm}
OUT=${2:?out}
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
exec /home/gabriele/mynah-s2s/.venv-v2/bin/python \
  /home/gabriele/fable-upb-staging/regression/upb_native/train_upb_native.py \
  --arm "$ARM" \
  --model-dir /home/gabriele/fable-upb-staging/regression/upb_native/english24l \
  --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --train-manifest /home/gabriele/fable-upb-staging/data/mls23clean/train_smoke.jsonl \
  --dev-manifest /home/gabriele/fable-upb-staging/data/mls23clean/dev_smoke.jsonl \
  --languages en,it,hi,xh,yo,sw,cs \
  --out "$OUT" --device cuda --dry-run
