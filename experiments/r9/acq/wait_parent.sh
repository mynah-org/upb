#!/usr/bin/env bash
# Wait (on the worker, no client needed) until a donor-admission parent has a COMPLETE final readout, trying the
# candidates in order at every check; write the chosen run name. usage: wait_parent.sh OUT_FILE TIMEOUT_S RUN [RUN...]
set -euo pipefail
OUT=${1:?}; LIMIT=${2:?}; shift 2
RUNS=/home/gabriele/fable-upb-staging/regression/upb_native_r9/runs
T0=$(date +%s)
while true; do
  for r in "$@"; do
    f="$RUNS/$r/eval_final_raw/results.json"
    if [[ -s "$f" ]] && grep -q '"status":"COMPLETE"' "$f"; then
      echo "$r" > "$OUT"
      printf '{"status":"READY","parent":"%s","waited_s":%s}\n' "$r" "$(( $(date +%s) - T0 ))" > "$OUT.json"
      cat "$OUT.json"; exit 0
    fi
  done
  if (( $(date +%s) - T0 > LIMIT )); then
    printf '{"status":"NO_PARENT","waited_s":%s}\n' "$(( $(date +%s) - T0 ))" > "$OUT.json"; cat "$OUT.json"; exit 0
  fi
  sleep 300
done
