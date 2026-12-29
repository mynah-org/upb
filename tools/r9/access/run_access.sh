#!/usr/bin/env bash
# Encoder-only holdout: fresh encoder on the frozen backbone of a parent run, trained without the held-out phone.
# usage: run_access.sh NAME ARM PHONE PARENT_CHECKPOINT [train_access options...]
set -euo pipefail
NAME=${1:?}; ARM=${2:?}; PHONE=${3:?}; PARENT=${4:?}; shift 4
STAGE=/home/gabriele/fable-upb-staging; R9=$STAGE/regression/upb_native_r9
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
RUN=$R9/runs/$NAME
test -s "$PARENT"; test ! -e "$RUN/train/results.json"
free=$(df --output=avail -BG "$R9" | tail -1 | tr -dc 0-9); (( free >= 125 )) || { echo "free-space reserve: ${free} GB" >&2; exit 5; }
python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['status']=='ADMITTED' else 1)" "$STAGE/data/r9pool7s/POOL_ADMISSION.json"
HM=$R9/panels/holdout/r9pool7s_no_$(printf '%s' "$PHONE" | od -An -tx1 | tr -d ' \n').jsonl
python3 "$R9/v2/filter_holdout.py" "$STAGE/data/r9pool7s/train.jsonl" "$PHONE" "$HM"
mkdir -p "$RUN"; cp "$HM.audit.json" "$RUN/HOLDOUT.json"
sha256sum "$R9"/v2/upbn/*.py "$PARENT" "$HM" > "$RUN/source_hashes.sha256"
exec /home/gabriele/mynah-s2s/.venv-v2/bin/python "$R9/v2/upbn/train_access.py" --arm "$ARM" --backbone-from "$PARENT" \
  --model-dir "$STAGE/regression/upb_native/english24l" --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --train-manifest "$HM" --dev-manifest "$STAGE/data/mls23clean/dev.jsonl" --out "$RUN/train" "$@"
