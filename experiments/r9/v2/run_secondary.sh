#!/usr/bin/env bash
# Secondary outcomes of the SSL-alignment screen (CPU): baseline W1-DROP (and the wrapped weight-0 arm when it
# exists) against the arms present on this worker, per step and weight set. usage: run_secondary.sh OUT_DIR ARM...
set -euo pipefail
OUT=${1:?}; shift
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9; V2=$R9/v2; RUNS=$R9/runs
REAL=$R9/summaries/real_rows_panel_dev.jsonl
test -s "$REAL"; mkdir -p "$OUT"
BASE=$RUNS/W1-DROP; [[ -d "$BASE/eval_004000_ema" ]] || BASE=$R9/peer_runs/W1-DROP
cp "$HOME/stit-integration/SOURCE_COMMIT" "$OUT/stit_source_commit.txt"
sha256sum "$V2/secondary_outcomes.py" "$REAL" > "$OUT/source_hashes.sha256"
n=0
for step in 002000 004000; do for w in ema raw; do
  L=("DROP=$BASE/eval_${step}_$w")
  test -s "$BASE/eval_${step}_$w/recognition.json"
  for arm in ZERO "$@"; do
    d=$RUNS/W3R-$arm/eval_${step}_$w; [[ -d "$d" ]] || d=$R9/peer_runs/W3R-$arm/eval_${step}_$w
    [[ -s "$d/recognition.json" ]] && L+=("$arm=$d")
  done
  (( ${#L[@]} >= 2 )) || continue
  "$STAGE/cpu.sh" "$V2/secondary_outcomes.py" "$OUT/secondary_${step}_$w.json" --stit "$HOME/stit-integration/src" --real "$REAL" \
    --train "$STAGE/data/mls23clean/train.jsonl" --flags "$STAGE/data/r9pool7s/heldout_sentence_flags.json" "${L[@]}" > "$OUT/secondary_${step}_$w.brief.json"
  n=$((n+1))
done; done
printf '{"status":"%s","files":%s}\n' "$([[ $n -gt 0 ]] && echo COMPLETE || echo NO_INPUT)" "$n" > "$OUT/results.json"
