#!/usr/bin/env bash
# No-SSL baseline of the SSL-alignment screen. W1-DROP (plain trainer) is the matched baseline only if the wrapped
# trainer at weight 0 reproduces it; this is measured (check), and a full wrapped weight-0 arm (train, eval) runs
# only when it does not. usage: run_repa_zero.sh check|train|eval ...
#   check OUT_DIR PLAIN_CKPT_250      -> OUT_DIR/results.json  EQUIVALENT | DIFFERENT
#   train CHECK_RESULTS RUN_DIR       -> RUN_DIR/train/results.json  (SKIPPED when EQUIVALENT)
#   eval  RUN_DIR STEP WEIGHTS        -> RUN_DIR/eval_<step>_<w>/results.json (SKIPPED when the arm was skipped)
set -euo pipefail
MODE=${1:?}; shift
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9; V2=$R9/v2
OPTS="--batch-size 8 --flow-batch-multiplier 1 --lr-backbone 1e-5 --lr-encoder 5e-4 --lr-min-ratio 1 --weight-decay 0 --steps 4000 --save-every 250,500,1000,2000,3000,4000 --seed 20261205 --repa-weight 0"
status() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status"))' "$1"; }
case "$MODE" in
  check)
    OUT=${1:?}; PLAIN=${2:?}; test -s "$PLAIN"; test ! -e "$OUT/results.json"
    bash "$V2/run_train_repa.sh" "$OUT" flat_v2 $OPTS --stop-at 250 --recipe old_drop_repa_zero_check > "$OUT.train.log" 2>&1 || { tail -5 "$OUT.train.log" >&2; exit 3; }
    "$STAGE/cpu.sh" "$V2/zero_compare.py" "$PLAIN" "$OUT/train/checkpoint_000250.pt" "$OUT/results.json"
    ;;
  train)
    CHECK=${1:?}; RUN=${2:?}
    if [[ "$(status "$CHECK")" == EQUIVALENT ]]; then
      mkdir -p "$RUN/train"
      printf '{"status":"SKIPPED","reason":"wrapped weight-0 trainer reproduces the plain run (%s): W1-DROP is the no-SSL baseline"}\n' "$CHECK" > "$RUN/train/results.json"
      exit 0
    fi
    exec bash "$V2/run_train_repa.sh" "$RUN" flat_v2 $OPTS --recipe old_drop_repa_zero
    ;;
  eval)
    RUN=${1:?}; STEP=${2:?}; W=${3:?}; OUT=$RUN/eval_$(printf %06d "$STEP")_$W
    if [[ "$(status "$RUN/train/results.json")" == SKIPPED ]]; then
      mkdir -p "$OUT"; printf '{"status":"SKIPPED","reason":"arm skipped"}\n' > "$OUT/results.json"; exit 0
    fi
    exec bash "$V2/run_eval.sh" "$OUT" "$RUN/train/checkpoint_$(printf %06d "$STEP").pt" "$R9/panels/panel_test8.jsonl" \
      --per-language 12 --seed 11 --seed 29 --cfg 1.0 --cfg 2.0 --unknown-language null --weights "$W" --expect-step "$STEP"
    ;;
  *) echo "unknown mode $MODE" >&2; exit 2;;
esac
