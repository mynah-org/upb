#!/usr/bin/env bash
# Gradient anatomy of Kabyle admission on the acquisition parent (diagnostic; see upbn/grad_conflict.py).
# usage: run_grad_conflict.sh NAME PARENT_CHECKPOINT
set -euo pipefail
NAME=${1:?}; PARENT=${2:?}
STAGE=/home/gabriele/fable-upb-staging; R9=$STAGE/regression/upb_native_r9
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
test -s "$PARENT"
REPLAY=$STAGE/data/mls23clean/train.jsonl
if python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['status']=='ADMITTED' else 1)" "$STAGE/data/r9pool7s/POOL_ADMISSION.json" 2>/dev/null; then
  REPLAY=$STAGE/data/r9pool7s/train.jsonl
fi
exec /home/gabriele/mynah-s2s/.venv-v2/bin/python "$R9/v2/upbn/grad_conflict.py" --parent "$PARENT" \
  --model-dir "$STAGE/regression/upb_native/english24l" --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --donor-manifest "$STAGE/run/kab1b/kab_train.jsonl" --donor-language kab --replay-manifest "$REPLAY" \
  --out "$R9/runs/$NAME"
