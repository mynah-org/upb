#!/usr/bin/env bash
# Secondary outcomes of the SSL-alignment screen (CPU): baseline W1-DROP (and the wrapped weight-0 arm when it
# exists) against the arms present on this worker, per step and weight set. usage: run_secondary.sh OUT_DIR ARM...
set -euo pipefail
OUT=${1:?}; shift
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9; V2=$R9/v2; RUNS=$R9/runs
REAL=$R9/summaries/raw_real_panel_dev.jsonl; RAW=$R9/summaries/raw_tokens
CTC=""
for c in /home/gabriele/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398 \
         /home/gabriele/frankenstein-lab/phon/hf/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398; do
  if [[ -d "$c" ]]; then CTC="$c"; break; fi
done
test -n "$CTC"
# raw recogniser tokens of one readout (CPU; reused when present, e.g. relayed from the other worker)
raw_of() { local name=$1 dir=$2 f=$RAW/$1.jsonl
  [[ -s "$f" ]] || DEVICE=cpu "$STAGE/cpu.sh" "$V2/raw_recognise.py" "$f" "$CTC" --eval-dir "$dir" >&2
  echo "$f"; }
test -s "$REAL"; mkdir -p "$OUT"
BASE=$RUNS/W1-DROP; [[ -d "$BASE/eval_004000_ema" ]] || BASE=$R9/peer_runs/W1-DROP
# pinned STIT copy: the lab copy when it records its commit, else the pinned snapshot relayed from the peer worker
STIT_ROOT=${STIT_ROOT:-$HOME/stit-integration}
[[ -s "$STIT_ROOT/SOURCE_COMMIT" ]] || STIT_ROOT=$(ls -d "$HOME"/stit-integration_pinned_* | head -1)
test -s "$STIT_ROOT/SOURCE_COMMIT"
cp "$STIT_ROOT/SOURCE_COMMIT" "$OUT/stit_source_commit.txt"
sha256sum "$V2/secondary_outcomes.py" "$V2/raw_recognise.py" "$REAL" > "$OUT/source_hashes.sha256"
n=0
for step in 002000 004000; do for w in ema raw; do
  L=("DROP=$BASE/eval_${step}_$w@$(raw_of W1-DROP_eval_${step}_$w "$BASE/eval_${step}_$w")")
  test -s "$BASE/eval_${step}_$w/recognition.json"
  for arm in ZERO "$@"; do
    d=$RUNS/W3R-$arm/eval_${step}_$w; [[ -d "$d" ]] || d=$R9/peer_runs/W3R-$arm/eval_${step}_$w
    [[ -s "$d/recognition.json" ]] && L+=("$arm=$d@$(raw_of W3R-${arm}_eval_${step}_$w "$d")")
  done
  (( ${#L[@]} >= 2 )) || continue
  "$STAGE/cpu.sh" "$V2/secondary_outcomes.py" "$OUT/secondary_${step}_$w.json" --stit "$STIT_ROOT/src" --real "$REAL" \
    --train "$STAGE/data/mls23clean/train.jsonl" --flags "$STAGE/data/r9pool7s/heldout_sentence_flags.json" "${L[@]}" > "$OUT/secondary_${step}_$w.brief.json"
  n=$((n+1))
done; done
# independent recogniser (ZIPA, CPU) on the same generations: the registered recogniser is the alignment teacher
if [[ -x "$HOME/stit-backends/zipa-venv/bin/python" && -s "$HOME/stit-backends/out/zipa_small_cells.json" ]]; then
  for step in 002000 004000; do for w in ema raw; do
    for arm in DROP ZERO "$@"; do
      if [[ $arm == DROP ]]; then d=$RUNS/W1-DROP/eval_${step}_$w; else d=$RUNS/W3R-$arm/eval_${step}_$w; fi
      o=$R9/summaries/independent/$(basename "$(dirname "$d")")_eval_${step}_$w
      [[ -d "$d/gen/wav" && ! -s "$o/results.json" ]] || continue
      "$STAGE/cpu.sh" "$V2/independent_per.py" "$d" "$o" > "$o.brief.json" 2> "$o.log" || echo "independent backend failed for $d" >&2
    done
  done; done
else
  echo "independent backend not installed on this worker" > "$OUT/independent_backend_missing.txt"
fi
printf '{"status":"%s","files":%s}\n' "$([[ $n -gt 0 ]] && echo COMPLETE || echo NO_INPUT)" "$n" > "$OUT/results.json"
