#!/usr/bin/env bash
# Donor admission (Kabyle) with the revision-3 trainer (v3/upbn/acquire3.py). Same data, receipt and free-space
# reserve as acq/run_acq_train.sh, which stays the runner of the revision-2 trainer.
# usage: run_acq3_train.sh NAME PARENT_CHECKPOINT [acquire3 options...]
set -euo pipefail
NAME=${1:?}; PARENT=${2:?}; shift 2
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9
RUN=$R9/runs/$NAME
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
test -s "$PARENT"; test ! -e "$RUN/train/results.json" || { [[ " $* " == *" --resume "* ]] || exit 6; }
need_gb() { local free; free=$(df --output=avail -BG "$R9" | tail -1 | tr -dc 0-9); if (( free < $1 + 100 )); then
  echo "free-space reserve: ${free} GB free, run needs about $1 GB + 100 GB reserve" >&2; exit 5; fi; }
need_gb 25
REPLAY=$STAGE/data/r9pool7s/train.jsonl
python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['status']=='ADMITTED' else 1)" "$STAGE/data/r9pool7s/POOL_ADMISSION.json"
( cd "$R9/v3" && sha256sum -c SOURCES.sha256 --quiet )          # the deployed revision-3 sources are the recorded ones
mkdir -p "$RUN"
sha256sum "$R9"/v3/upbn/*.py "$PARENT" "$STAGE/run/kab1b/kab_train.jsonl" "$STAGE/run/kab1b/kab_eval.jsonl" \
  "$REPLAY" > "$RUN/source_hashes.sha256"
cp -n "$R9/v3/DONOR_RECEIPT.json" "$RUN/DONOR_RECEIPT.json"
exec /home/gabriele/mynah-s2s/.venv-v2/bin/python "$R9/v3/upbn/acquire3.py" --parent "$PARENT" \
  --model-dir "$STAGE/regression/upb_native/english24l" --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --donor-manifest "$STAGE/run/kab1b/kab_train.jsonl" --donor-dev-manifest "$STAGE/run/kab1b/kab_eval.jsonl" --donor-language kab \
  --replay-manifest "$REPLAY" --replay-dev-manifest "$STAGE/data/mls23clean/dev.jsonl" \
  --out "$RUN/train" "$@"
