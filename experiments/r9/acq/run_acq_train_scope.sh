#!/usr/bin/env bash
# Arm A6: the A2K recipe with the trainable layers chosen by the gradient anatomy instead of a priori.
# Runs only when the anatomy says the two scopes differ (rule fixed in upbn/grad_conflict.py); otherwise it
# records the skip and trains nothing. usage: run_acq_train_scope.sh NAME PARENT GC_RESULTS [acquire options...]
set -euo pipefail
NAME=${1:?}; PARENT=${2:?}; GC=${3:?}; shift 3
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
test -s "$GC"
read -r verdict spec < <(python3 -c "import json,sys; d=json.load(open(sys.argv[1]))['decision']; print(d['scope'], d['data_scope_spec'])" "$GC")
if [[ "$verdict" != SCOPE_DIFFERS ]]; then
  mkdir -p "$R9/runs/$NAME/train"
  printf '{"status":"SKIPPED","reason":"gradient anatomy: %s, the a-priori scope stands","anatomy":"%s"}\n' "$verdict" "$GC" > "$R9/runs/$NAME/train/results.json"
  cat "$R9/runs/$NAME/train/results.json"; exit 0
fi
exec bash "$R9/acq/run_acq_train.sh" "$NAME" "$PARENT" "$@" --selective-layers "$spec"
