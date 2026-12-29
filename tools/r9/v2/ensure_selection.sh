#!/usr/bin/env bash
# Fallback selection (contract repair only) when wave 1 produced none. Never overwrites an existing selection.
F=/home/gabriele/fable-upb-staging/regression/upb_native_r9/runs/W1_SELECTION.json
[[ -s "$F" ]] && exit 0
printf '%s\n' '{"status": "FALLBACK", "selected_arm": "W1-DROP", "batch_size": 8, "weights": "raw", "cfg": 2.0, "score": null, "recipe_args": "--batch-size 8 --flow-batch-multiplier 1 --lr-backbone 1e-5 --lr-encoder 5e-4 --lr-min-ratio 1 --weight-decay 0 --recipe old_drop", "note": "written by ensure_selection.sh: no wave-1 selection existed"}' > "$F"
