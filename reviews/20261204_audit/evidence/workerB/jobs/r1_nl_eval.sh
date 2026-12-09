#!/bin/bash
# R1 new-language evaluation: serving-regime generation on held-out speakers, base + every available delta, recognition with the
# real-speech floor, per-phone competence, preservation; $1 run dir; env NL = plan/manifest dir, R1PFX = queue id prefix ("" = base only)
source "$(dirname "$0")/common.sh"
B=${NL:-/home/gabriele/fable-upb-staging/run/ta}; O=$1/gen; RUNDIR=$1
DELTAS=()
if [ -n "${R1PFX:-}" ]; then for spec in lora=$R1PFX-lora:001500 lora500=$R1PFX-lora:000500 table_only=$R1PFX-table_only:001500 replay_only=$R1PFX-replay_only:001500; do
  n=${spec%%=*}; rest=${spec#*=}; d=$(latest ${rest%%:*}); f=$d/train/delta_${rest##*:}.safetensors
  if [ -n "$d" ] && [ -f "$f" ]; then DELTAS+=(--delta "$n=$f"); else echo "SKIPPED MODEL $n (no checkpoint)"; fi
done; fi
preflight_failed() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUNDIR/results.json','w'))"; exit 0; }
timeout 900 $PY $X/p4_acquisition/generate_acquisition.py --model-dir $M --pocket-root $P --phoneme-root $R --plan $B/plan.json \
  --eval-manifest $B/eval.jsonl --n-bins 4006 --max-items 1 --seed 11 --max-frames 60 "${DELTAS[@]:0:2}" --device cuda --out $1/preflight > $1/preflight.log 2>&1 || preflight_failed generate
echo PREFLIGHT_OK
$PY $X/p4_acquisition/generate_acquisition.py --model-dir $M --pocket-root $P --phoneme-root $R --plan $B/plan.json \
  --eval-manifest $B/eval.jsonl --n-bins 4006 --max-items ${ITEMS:-40} --seed 11 --seed 12 "${DELTAS[@]}" --device cuda --out $O | tail -15
score $O base
$PY $X/bin/phone_competence.py --per $O/per.json --results $O/results.json --ctc-model-dir $CTC --device cuda --out $O/phone_competence.json | tail -5 || true
cp $O/recognition.json $1/results.json
