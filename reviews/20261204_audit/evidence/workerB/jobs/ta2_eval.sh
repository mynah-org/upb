#!/bin/bash
# Track B: Tamil acquisition readout. Serving-regime generation on held-out speakers, base + the deltas named in DELTAS
# ("name=jobid:step ..."), recogniser scoring with the real-speech floor, preservation; $1 run dir; env NL = plan / manifest dir
source "$(dirname "$0")/common.sh"
B=${NL:-/home/gabriele/fable-upb-staging/run/ta2}; O=$1/gen; RUNDIR=$1
DELTAS_ARG=()
for spec in ${DELTAS:-}; do n=${spec%%=*}; rest=${spec#*=}; d=$(latest ${rest%%:*}); f=$d/train/delta_${rest##*:}.safetensors
  if [ -n "$d" ] && [ -f "$f" ]; then DELTAS_ARG+=(--delta "$n=$f"); else echo "SKIPPED MODEL $n (no checkpoint $f)"; fi
done
preflight_failed() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUNDIR/results.json','w'))"; exit 0; }
timeout 900 $PY $X/p4_acquisition/generate_acquisition.py --model-dir $M --pocket-root $P --phoneme-root $R --plan $B/plan.json \
  --eval-manifest $B/eval.jsonl --n-bins 4006 --max-items 1 --seed 11 --max-frames 60 "${DELTAS_ARG[@]:0:2}" --device cuda --out $1/preflight > $1/preflight.log 2>&1 || preflight_failed generate
echo PREFLIGHT_OK
$PY $X/p4_acquisition/generate_acquisition.py --model-dir $M --pocket-root $P --phoneme-root $R --plan $B/plan.json \
  --eval-manifest $B/eval.jsonl --n-bins 4006 --max-items ${ITEMS:-40} --seed 11 --seed 12 "${DELTAS_ARG[@]}" --device cuda --out $O | tail -15
score $O base
cp $O/recognition.json $1/results.json
