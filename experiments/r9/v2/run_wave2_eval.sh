#!/usr/bin/env bash
# Evaluate a wave-2 run at a share of its planned steps. usage: run_wave2_eval.sh NAME half|final raw|ema [options]
set -euo pipefail
NAME=${1:?}; WHEN=${2:?}; W=${3:?}; shift 3
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
STEPS=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['steps'])" "$R9/runs/$NAME/train/config.json")
case "$WHEN" in half) STEP=$((STEPS / 2));; final) STEP=$STEPS;; *) echo "half|final" >&2; exit 2;; esac
exec bash "$R9/v2/run_eval.sh" "$R9/runs/$NAME/eval_${WHEN}_$W" "$R9/runs/$NAME/train/checkpoint_$(printf '%06d' "$STEP").pt" \
  "$R9/panels/panel_test8.jsonl" --seed 11 --seed 29 --cfg 1.0 --cfg 2.0 --unknown-language null --weights "$W" --expect-step "$STEP" "$@"
