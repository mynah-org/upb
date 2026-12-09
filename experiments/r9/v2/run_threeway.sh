#!/usr/bin/env bash
# Three-arm secondary readout of the SSL-alignment screen on ONE worker, using the peer's readouts pulled by
# peer_sync.sh (no third machine). Waits for the peer arm's readouts (checks every 5 min, up to MAX_WAIT_S), then
# runs secondary_outcomes.py with no-SSL baseline, wrapped weight-0 arm (if it ran), SHUF and REPA.
# Raw recogniser tokens of peer readouts come from the peer's summaries (their audio is not here).
# usage: run_threeway.sh OUT_DIR
set -euo pipefail
OUT=${1:?}
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9; V2=$R9/v2
REAL=$R9/summaries/raw_real_panel_dev.jsonl
MAX=${MAX_WAIT_S:-64800}; t=0
find_eval() { for b in "$R9/runs" "$R9/peer/runs" "$R9/peer_runs"; do [[ -s "$b/$1/recognition.json" ]] && { echo "$b/$1"; return; }; done; }
find_raw() { for b in "$R9/summaries/raw_tokens" "$R9/peer/summaries/raw_tokens"; do [[ -s "$b/$1.jsonl" ]] && { echo "$b/$1.jsonl"; return; }; done; }
ready() { for a in REPA SHUF; do for e in eval_002000_ema eval_004000_ema; do
  [[ -n "$(find_eval W3R-$a/$e)" && -n "$(find_raw W3R-${a}_$e)" ]] || return 1; done; done; }
until ready; do sleep 300; t=$((t+300)); if (( t >= MAX )); then mkdir -p "$OUT"; printf '{"status":"PEER_NOT_READY","waited_s":%s}\n' "$t" > "$OUT/results.json"; exit 0; fi; done
mkdir -p "$OUT"; n=0
for step in 002000 004000; do for w in ema raw; do
  L=()
  for pair in DROP:W1-DROP ZERO:W3R-ZERO SHUF:W3R-SHUF REPA:W3R-REPA; do
    lab=${pair%%:*}; run=${pair##*:}; d=$(find_eval "$run/eval_${step}_$w"); r=$(find_raw "${run}_eval_${step}_$w")
    [[ -n "$d" && -n "$r" && -s "$d/recognition_input.json" && -s "$d/gen/results.json" ]] && L+=("$lab=$d@$r")
  done
  (( ${#L[@]} >= 3 )) || continue
  "$STAGE/cpu.sh" "$V2/secondary_outcomes.py" "$OUT/threeway_${step}_$w.json" --stit "$HOME/stit-integration/src" --real "$REAL" \
    --train "$STAGE/data/mls23clean/train.jsonl" --flags "$STAGE/data/r9pool7s/heldout_sentence_flags.json" "${L[@]}" > "$OUT/threeway_${step}_$w.brief.json"
  n=$((n+1))
done; done
printf '{"status":"%s","files":%s,"waited_s":%s}\n' "$([[ $n -gt 0 ]] && echo COMPLETE || echo NO_INPUT)" "$n" "$t" > "$OUT/results.json"
