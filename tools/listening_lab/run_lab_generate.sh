#!/usr/bin/env bash
# Audio for laboratory cases that no readout has: the PINNED evaluator on a manifest of explicit rows (text, IPA,
# explicit voice prompt; no target recording and no calibrated scorer is needed to generate and listen). GPU: through
# the queue only. The evaluator's own contract (checkpoint, sources, prompt) is what the laboratory checks at
# ingestion. Refuses an existing output. usage: run_lab_generate.sh OUT_GEN_DIR CHECKPOINT MANIFEST.jsonl [evaluator options]
set -euo pipefail
OUT=${1:?}; CKPT=${2:?}; MAN=${3:?}; shift 3
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
CFG=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('cfg', 2.0))" "$R9/runs/W1_SELECTION.json" 2>/dev/null || echo 2.0)
test -s "$CKPT"; test -s "$MAN"; test ! -e "$OUT"
mkdir -p "$(dirname "$OUT")"
"$PY" "$R9/v2/eval_upb_native.py" --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" \
  --pocket-root "$REMOTE/upb-pocket-tts" --phoneme-root "$REMOTE/upb-remote" --manifest "$MAN" --out "$OUT" \
  --seed 11 --cfg "$CFG" --lang-mode true --unknown-language null --min-seconds 0 --max-seconds 60 "$@"
