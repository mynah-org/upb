#!/bin/bash
# Beja quantity readout for contextual-encoder arms (frozen backbone, no Beja training); $1 run dir, then NAME=QUEUE_ID ...
source "$(dirname "$0")/common.sh"
B=/home/gabriele/fable-upb-staging/run/beja; O=$1/beja; mkdir -p $1; shift
ARMS=(); for a in "$@"; do d=$(latest ${a#*=}); if [ -n "$d" ] && [ -f "$d/cpe_checkpoint.safetensors" ]; then ARMS+=(--cpe "${a%%=*}=$d"); else echo "SKIPPED ARM $a (no checkpoint)"; fi; done
RUNDIR=${O%/beja}
preflight_failed() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUNDIR/results.json','w'))"; exit 0; }
timeout 900 $PY $X/r1_beja/generate_beja.py --model-dir $M --pocket-root $P --phoneme-root $R --eval $B/eval.jsonl "${ARMS[@]:0:2}" \
  --cpe-package /home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder --max-items 2 --seed 11 --n-bins 4006 --device cuda --out $RUNDIR/preflight > $RUNDIR/preflight.log 2>&1 || preflight_failed generate
echo PREFLIGHT_OK
$PY $X/r1_beja/generate_beja.py --model-dir $M --pocket-root $P --phoneme-root $R --eval $B/eval.jsonl "${ARMS[@]}" \
  --cpe-package /home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder \
  --save-wav 100000 --max-items 150 --seed 11 --seed 12 --n-bins 4006 --device cuda --out $O | tail -12
$PY $X/r1_beja/beja_quantity.py --results $O/results.json --real $B/real_durations.json --eval-speaker beja1238_ZH --out $O/quantity.json
cp $O/quantity.json ${O%/beja}/results.json
