#!/usr/bin/env bash
# Resumable variant of ../run_eval.sh for the recovery lane (evaluator with a generation journal, 2026-12-09).
# Generation goes to a STABLE directory named after the queue entry, so a retry after a time limit continues the
# panel instead of regenerating it; the queue run directory gets links to the stable outputs, so tools that read
# RUN_DIR/gen keep working. Between rows the evaluation gives way to dependency-critical entries of the train and
# acquisition lanes (wave-1 / wave-2 parent readouts, recipe selection, acquisition readouts).
# usage: run_eval.sh RUN_DIR CHECKPOINT MANIFEST [evaluator options...]
set -euo pipefail
RUN=${1:?queue run directory}; CKPT=${2:?full checkpoint}; MANIFEST=${3:?manifest}; shift 3
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
ID=$(basename "$RUN" | sed -E 's/-20[0-9]{6}T[0-9]{6}Z$//')
OUT=${STABLE_OUT:-$R9/runs/RECOVER/$ID}
PATTERN=${YIELD_PATTERN-'(W1|W2|W2FB)-[A-Z0-9]+-EVAL|W1-SELECT|ACQ-.*-EVAL'}
CTC=""
for c in "$REMOTE/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398" \
         /home/gabriele/frankenstein-lab/phon/hf/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398; do
  if [[ -d "$c" ]]; then CTC="$c"; break; fi
done
test -n "$CTC"; test -s "$CKPT"; test -s "$MANIFEST"
mkdir -p "$RUN" "$OUT"
# GB10 unified memory: a model load needs free (not merely reclaimable) memory; drop the clean page cache first
# when little is free (2026-12-09: CUDA out of memory at load with 25 GB free and 73 GB cached).
read -r free cached < <(awk '/^MemFree:/{f=$2} /^Cached:/{c=$2} END{print int(f/1048576), int(c/1048576)}' /proc/meminfo)
if (( free < 40 && cached > 20 )); then sync; sudo -n sh -c 'echo 1 > /proc/sys/vm/drop_caches' || true; fi
sha256sum "$R9/r3/eval_upb_native.py" "$R9/r3/run_eval.sh" "$MANIFEST" "$STAGE/fable-experiments/bin/score_recognition.py" > "$OUT/source_hashes.sha256"
T0=$(date +%s)
if [[ -s "$OUT/gen/results.json" ]] && grep -q '"status": "COMPLETE"' "$OUT/gen/results.json"; then
  echo "generation already complete in $OUT/gen: reused"
else
  [[ -e "$OUT/gen/results.json" ]] && { echo "a non-complete result exists in $OUT/gen: not overwritten" >&2; exit 3; }
  YIELD=()
  if [[ -n "$PATTERN" ]]; then
    for hb in "$REMOTE"/worker-runtime/*r9t/heartbeat.json "$REMOTE"/worker-runtime/*r9x/heartbeat.json; do
      [[ -e "$hb" ]] && YIELD+=(--yield-heartbeat "$hb")
    done
    YIELD+=(--yield-pattern "$PATTERN")
  fi
  RESUME=(); [[ -e "$OUT/gen/records.partial.jsonl" ]] && RESUME=(--resume)
  "$PY" "$R9/r3/eval_upb_native.py" --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" \
    --pocket-root "$REMOTE/upb-pocket-tts" --phoneme-root "$REMOTE/upb-remote" \
    --manifest "$MANIFEST" --out "$OUT/gen" "${RESUME[@]}" "${YIELD[@]}" "$@"
fi
T1=$(date +%s)
"$PY" "$STAGE/regression/upb_native/prepare_recognition_input.py" "$OUT/gen/results.json" "$OUT/recognition_input.json"
set +e
"$PY" "$STAGE/fable-experiments/bin/score_recognition.py" --results "$OUT/recognition_input.json" --ctc-model-dir "$CTC" \
  --out "$OUT/recognition.json" --device cuda --max-real-per 0.40 --reference-condition "${REFERENCE_CONDITION:-upb_true_cfg2}" \
  > "$OUT/recognition.log" 2>&1
rc=$?
set -e
printf 'generation_s %s\nscoring_s %s\n' "$((T1 - T0))" "$(( $(date +%s) - T1 ))" > "$OUT/stage_seconds.txt"
for f in gen recognition.json recognition_input.json recognition.log source_hashes.sha256 stage_seconds.txt; do
  [[ -e "$OUT/$f" && ! -e "$RUN/$f" ]] && ln -s "$OUT/$f" "$RUN/$f"
done
if [[ $rc -ne 0 || ! -s "$OUT/recognition.json" ]]; then
  printf '{"status":"SCORING_FAILED","generation":"%s/gen/results.json","scorer_rc":%s}\n' "$OUT" "$rc" > "$RUN/results.json"
  tail -5 "$OUT/recognition.log" >&2
  exit 4
fi
printf '{"status":"COMPLETE","generation":"%s/gen/results.json","recognition":"%s/recognition.json","checkpoint":"%s"}\n' "$OUT" "$OUT" "$CKPT" > "$RUN/results.json"
cp "$RUN/results.json" "$OUT/results.json"
