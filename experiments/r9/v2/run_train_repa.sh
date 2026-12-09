#!/usr/bin/env bash
# UPB-native joint training with the training-only SSL alignment term (upbn/train_repa.py); same data setup and
# options as run_train.sh. usage: run_train_repa.sh RUN_DIR ARM [trainer and --repa-* options...]
set -euo pipefail
RUN=${1:?run directory}; ARM=${2:?arm}; shift 2
STAGE=/home/gabriele/fable-upb-staging
V2=$STAGE/regression/upb_native_r9/v2
DATA=$STAGE/data/mls23clean
MODEL=$STAGE/regression/upb_native/english24l
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
TRAIN=${TRAIN_MANIFEST:-$DATA/train.jsonl}; DEV=${DEV_MANIFEST:-$DATA/dev.jsonl}
TEACHER=""
for c in "$REMOTE/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398" \
         /home/gabriele/frankenstein-lab/phon/hf/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398; do
  if [[ -d "$c" ]]; then TEACHER="$c"; break; fi
done
test -n "$TEACHER"
mkdir -p "$RUN"
case "$RUN/train" in "$STAGE"/*) ;; *) echo "run dir outside the lab roots" >&2; exit 2;; esac
read -r free cached < <(awk '/^MemFree:/{f=$2} /^Cached:/{c=$2} END{print int(f/1048576), int(c/1048576)}' /proc/meminfo)
if (( free < 40 && cached > 20 )); then sync; sudo -n sh -c 'echo 1 > /proc/sys/vm/drop_caches' || true; fi
sha256sum "$V2"/upbn/*.py "$MODEL/model.safetensors" "$MODEL/tokenizer.json" "$TRAIN" "$DEV" "$DATA/test.jsonl" > "$RUN/source_hashes.sha256"
exec /home/gabriele/mynah-s2s/.venv-v2/bin/python "$V2/upbn/train_repa.py" --repa-teacher "$TEACHER" --arm "$ARM" \
  --model-dir "$MODEL" --pocket-root "$REMOTE/upb-pocket-tts" \
  --train-manifest "$TRAIN" --dev-manifest "$DEV" --host-manifest "$DATA/test.jsonl" --host-languages rw \
  --languages "${LANGS:-en,it,hi,xh,yo,sw,cs}" --out "$RUN/train" "$@"
