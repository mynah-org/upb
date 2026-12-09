#!/usr/bin/env bash
# Full-checkpoint free-running generation (fail-closed contract) followed by calibrated phone recognition.
# usage: run_eval.sh OUT CHECKPOINT MANIFEST [evaluator options...]
set -euo pipefail
OUT=${1:?output directory}; CKPT=${2:?full checkpoint}; MANIFEST=${3:?manifest}; shift 3
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
CTC=""
for c in "$REMOTE/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398" \
         /home/gabriele/frankenstein-lab/phon/hf/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398; do
  if [[ -d "$c" ]]; then CTC="$c"; break; fi
done
test -n "$CTC"; test -s "$CKPT"; test -s "$MANIFEST"
mkdir -p "$OUT"
sha256sum "$R9/eval_upb_native.py" "$R9/run_eval.sh" "$MANIFEST" "$STAGE/fable-experiments/bin/score_recognition.py" > "$OUT/source_hashes.sha256"
"$PY" "$R9/eval_upb_native.py" --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" \
  --pocket-root "$REMOTE/upb-pocket-tts" --phoneme-root "$REMOTE/upb-remote" \
  --manifest "$MANIFEST" --out "$OUT/gen" "$@"
"$PY" "$STAGE/regression/upb_native/prepare_recognition_input.py" "$OUT/gen/results.json" "$OUT/recognition_input.json"
set +e
"$PY" "$STAGE/fable-experiments/bin/score_recognition.py" --results "$OUT/recognition_input.json" --ctc-model-dir "$CTC" \
  --out "$OUT/recognition.json" --device cuda --max-real-per 0.40 --reference-condition "${REFERENCE_CONDITION:-upb_true_cfg2}" \
  > "$OUT/recognition.log" 2>&1
rc=$?
set -e
if [[ $rc -ne 0 || ! -s "$OUT/recognition.json" ]]; then
  printf '{"status":"SCORING_FAILED","generation":"%s/gen/results.json","scorer_rc":%s}\n' "$OUT" "$rc" > "$OUT/results.json"
  tail -5 "$OUT/recognition.log" >&2
  exit 4
fi
printf '{"status":"COMPLETE","generation":"%s/gen/results.json","recognition":"%s/recognition.json","checkpoint":"%s"}\n' "$OUT" "$OUT" "$CKPT" > "$OUT/results.json"
