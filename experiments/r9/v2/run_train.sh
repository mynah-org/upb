#!/usr/bin/env bash
# UPB-native joint training, contract revision 2. usage: run_train.sh RUN_DIR ARM [trainer options...]
# TRAIN_MANIFEST / DEV_MANIFEST / LANGS override the default 7-language mls23clean setup.
set -euo pipefail
RUN=${1:?run directory}; ARM=${2:?arm}; shift 2
STAGE=/home/gabriele/fable-upb-staging
V2=$STAGE/regression/upb_native_r9/v2
DATA=$STAGE/data/mls23clean
MODEL=$STAGE/regression/upb_native/english24l
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
TRAIN=${TRAIN_MANIFEST:-$DATA/train.jsonl}; DEV=${DEV_MANIFEST:-$DATA/dev.jsonl}
mkdir -p "$RUN"
case "$RUN/train" in "$STAGE"/*|/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/*) ;; *) echo "run dir outside the lab roots" >&2; exit 2;; esac
sha256sum "$V2"/upbn/*.py "$MODEL/model.safetensors" "$MODEL/tokenizer.json" "$TRAIN" "$DEV" "$DATA/test.jsonl" > "$RUN/source_hashes.sha256"
exec /home/gabriele/mynah-s2s/.venv-v2/bin/python "$V2/upbn/train.py" --arm "$ARM" \
  --model-dir "$MODEL" --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --train-manifest "$TRAIN" --dev-manifest "$DEV" --host-manifest "$DATA/test.jsonl" --host-languages rw \
  --languages "${LANGS:-en,it,hi,xh,yo,sw,cs}" --out "$RUN/train" "$@"
