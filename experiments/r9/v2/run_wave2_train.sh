#!/usr/bin/env bash
# Wave-2 training with the recipe selected from wave 1, on the larger pool, at a fixed row exposure.
# usage: run_wave2_train.sh NAME ARM EXPOSURE_ROWS [trainer options...]
set -euo pipefail
NAME=${1:?}; ARM=${2:?}; EXPOSURE=${3:?}; shift 3
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
SEL=$R9/runs/W1_SELECTION.json
test -s "$SEL"
read -r BATCH RECIPE < <(python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print(s['batch_size'], s['recipe_args'])" "$SEL")
STEPS=$((EXPOSURE / BATCH))
SAVES=$(python3 -c "import sys; n=int(sys.argv[1]); print(','.join(str(x) for x in sorted({250,500,1000,n//4,n//2,3*n//4,n})))" "$STEPS")
export TRAIN_MANIFEST=/home/gabriele/fable-upb-staging/data/r9pool7/train.jsonl
# shellcheck disable=SC2086
exec bash "$R9/v2/run_train.sh" "$R9/runs/$NAME" "$ARM" $RECIPE --steps "$STEPS" --save-every "$SAVES" --eval-every 500 --seed 20261209 "$@"
