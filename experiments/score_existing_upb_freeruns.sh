#!/usr/bin/env bash
set -euo pipefail

OUT=${1:?output directory}
LANE=${2:?dgx1 or dgx2}
ARM=${3:?B or C}
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
BASE="$REMOTE/worker-runtime/$LANE/runs"
PYTHON=/home/gabriele/mynah-s2s/.venv-v2/bin/python
PREP=/home/gabriele/fable-upb-staging/regression/upb_native/prepare_recognition_input.py
SCORER=/home/gabriele/fable-upb-staging/fable-experiments/bin/score_recognition.py
MODEL_CANDIDATES=(
  /home/gabriele/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398
  /home/gabriele/frankenstein-lab/phon/hf/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398
)
MODEL=""
for candidate in "${MODEL_CANDIDATES[@]}"; do
  if [[ -d "$candidate" ]]; then MODEL="$candidate"; break; fi
done
test -n "$MODEL"
PREFIX="UPB-NATIVE-${ARM}-FREERUN"
TRAIN_PREFIX="UPB-NATIVE-${ARM}-OVERNIGHT-R1-"

mkdir -p "$OUT"
printf '{"schema":"upb-native-recognition-batch/1","arm":"%s","lane":"%s"}\n' "$ARM" "$LANE" > "$OUT/manifest.json"
for spec in "1000 1" "2000 2" "4000 4" "6000 6" "8000 8"; do
  read -r step label <<< "$spec"
  run_dir=$(find "$BASE" -maxdepth 1 -type d -name "${PREFIX}-${label}K-R1-*" | sort | tail -1)
  test -n "$run_dir"
  test -s "$run_dir/results.json"
  input="$OUT/${step}K_input.json"
  result="$OUT/${step}K_recognition.json"
  "$PYTHON" "$PREP" "$run_dir/results.json" "$input"
  set +e
  "$PYTHON" "$SCORER" --results "$input" --ctc-model-dir "$MODEL" --out "$result" --device cuda --max-real-per 0.40
  rc=$?
  set -e
  printf '{"step":%s,"run_dir":"%s","score":"%s","scorer_rc":%s}\n' "$step" "$run_dir" "$result" "$rc" >> "$OUT/manifest.jsonl"
done
printf '{"status":"COMPLETE","manifest":"%s/manifest.jsonl"}\n' "$OUT" > "$OUT/results.json"
