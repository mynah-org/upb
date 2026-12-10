#!/usr/bin/env bash
# Matched text x prompt x seed stopping experiment on one full checkpoint (EOS investigation, 2026-12-09).
# Builds the crossed manifest from a finished seed-variance run, generates it with the pinned evaluator under the
# recording loop (eos_factorial_gen.py), then scores recognition like r3/run_eval.sh. Resumable: the generation
# journal and the per-generation recordings live in a stable directory named after the queue entry.
# usage: run_factorial.sh RUN_DIR CHECKPOINT SEEDRUN_DIR PANEL [evaluator options...]
set -euo pipefail
RUN=${1:?queue run directory}; CKPT=${2:?full checkpoint}; SEEDRUN=${3:?seed-variance run}; PANEL=${4:?panel}; shift 4
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
ID=$(basename "$RUN" | sed -E 's/-20[0-9]{6}T[0-9]{6}Z$//')
# Progressive stages: several queue entries may share one stable directory (STABLE_ID). The journal key is
# (condition, row, seed) and does not depend on the seed list, so a later stage with more seeds reuses every
# finished generation and only adds the new ones; the earlier stage's result file is kept under a dated name.
OUT=$R9/runs/EOSFACT/${STABLE_ID:-$ID}
CTC=""
for c in "$REMOTE/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398" \
         /home/gabriele/frankenstein-lab/phon/hf/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398; do
  if [[ -d "$c" ]]; then CTC="$c"; break; fi
done
test -n "$CTC"; test -s "$CKPT"; test -s "$SEEDRUN/recognition_input.json"; test -s "$PANEL"
mkdir -p "$RUN" "$OUT"
# DESIGN_DIR: a manifest prepared beforehand (for example the voice-prompt intervention) is copied in instead
if [[ ! -s "$OUT/design/manifest.jsonl" ]]; then
  if [[ -n "${DESIGN_DIR:-}" ]]; then mkdir -p "$OUT/design"; cp "$DESIGN_DIR"/manifest.jsonl "$DESIGN_DIR"/*.json "$OUT/design/"
  else python3 "$R9/eos/build_factorial.py" "$SEEDRUN" "$PANEL" "$OUT/design"; fi
fi
MANIFEST=$OUT/design/manifest.jsonl
read -r free cached < <(awk '/^MemFree:/{f=$2} /^Cached:/{c=$2} END{print int(f/1048576), int(c/1048576)}' /proc/meminfo)
if (( free < 40 && cached > 20 )); then sync; sudo -n sh -c 'echo 1 > /proc/sys/vm/drop_caches' || true; fi
sha256sum "$R9/r3/eval_upb_native.py" "$R9/eos/eos_factorial_gen.py" "$R9/eos/build_factorial.py" "$R9/eos/run_factorial.sh" \
  "$MANIFEST" "$STAGE/fable-experiments/bin/score_recognition.py" > "$OUT/source_hashes.sha256"
T0=$(date +%s)
if [[ -n "${STABLE_ID:-}" && -s "$OUT/gen/results.json" && ! -e "$OUT/gen/results.before_$ID.json" ]] \
   && grep -q '"status": "COMPLETE"' "$OUT/gen/results.json"; then
  mv "$OUT/gen/results.json" "$OUT/gen/results.before_$ID.json"      # the previous stage's result, kept
fi
if [[ -s "$OUT/gen/results.json" ]] && grep -q '"status": "COMPLETE"' "$OUT/gen/results.json"; then
  echo "generation already complete in $OUT/gen: reused"
else
  [[ -e "$OUT/gen/results.json" ]] && { echo "a non-complete result exists in $OUT/gen: not overwritten" >&2; exit 3; }
  RESUME=(); [[ -e "$OUT/gen/records.partial.jsonl" ]] && RESUME=(--resume)
  "$PY" "$R9/eos/eos_factorial_gen.py" "$R9/r3/eval_upb_native.py" "$OUT/diag" \
    --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" \
    --pocket-root "$REMOTE/upb-pocket-tts" --phoneme-root "$REMOTE/upb-remote" \
    --manifest "$MANIFEST" --out "$OUT/gen" "${RESUME[@]}" "$@"
fi
T1=$(date +%s)
"$PY" "$STAGE/regression/upb_native/prepare_recognition_input.py" "$OUT/gen/results.json" "$OUT/recognition_input.json"
set +e
"$PY" "$STAGE/fable-experiments/bin/score_recognition.py" --results "$OUT/recognition_input.json" --ctc-model-dir "$CTC" \
  --out "$OUT/recognition.json" --device cuda --max-real-per 0.40 --reference-condition upb_true_cfg2 \
  > "$OUT/recognition.log" 2>&1
rc=$?
set -e
printf 'generation_s %s\nscoring_s %s\n' "$((T1 - T0))" "$(( $(date +%s) - T1 ))" > "$OUT/stage_seconds.txt"
n_diag=$(find "$OUT/diag" -name '*.npz' | wc -l)
# The wav2vec2 scorer rejects itself on a language whose real-speech floor fails (Yoruba does): that is a statement
# about the scorer, recorded here, not a failure of this experiment, whose outcomes are the stop behaviour and the
# recordings. Content is read with an independent recogniser afterwards.
SCORER=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status','NO_STATUS'))" "$OUT/recognition.json" 2>/dev/null || echo NO_RECOGNITION)
n_gen=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['records']))" "$OUT/recognition_input.json")
if [[ "$n_diag" -lt "$n_gen" ]]; then
  printf '{"status":"RECORDINGS_MISSING","generations":%s,"recordings":%s}\n' "$n_gen" "$n_diag" > "$RUN/results.json"; exit 4
fi
printf '{"status":"COMPLETE","generation":"%s/gen/results.json","diag":"%s/diag","generations":%s,"recordings":%s,"wav2vec2_scorer_status":"%s","scorer_rc":%s,"checkpoint":"%s"}\n' \
  "$OUT" "$OUT" "$n_gen" "$n_diag" "$SCORER" "$rc" "$CKPT" > "$RUN/results.json"
cp "$RUN/results.json" "$OUT/results.json"
