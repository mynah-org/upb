#!/usr/bin/env bash
# Wave-2 training with the recipe selected from wave 1, on the larger pool, at a fixed row exposure.
# usage: run_wave2_train.sh NAME ARM EXPOSURE_ROWS [trainer options...]
set -euo pipefail
NAME=${1:?}; ARM=${2:?}; EXPOSURE=${3:?}; shift 3
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
SEL=$R9/runs/W1_SELECTION.json
test -s "$SEL"
read -r BATCH RECIPE < <(python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print(s['batch_size'], s['recipe_args'])" "$SEL")
# Time budget (measured 2026-12-09 with three lanes sharing a GPU: about 1 h per 32K row exposures): the held-out
# families (any `--holdout-segments` arm) run at HALF the requested exposure so that parents, both holdout
# families and donor admission fit the authorised window. All arms of one family keep the same exposure.
case " $* " in *" --holdout-segments "*) EXPOSURE=$((EXPOSURE / 2)); echo "holdout family: exposure $EXPOSURE rows";; esac
STEPS=$((EXPOSURE / BATCH))
# Full resumable states (measured 5.0 GB each: backbone, encoder, EMA, optimiser, RNGs incl. the flow generator,
# sampler, configuration) at init, 2K, 4K, 6K, 8K, the half step and the final step. The 250 / 500 / 1K states
# were dropped on 2026-12-09 20:40 UTC for runs started after that time (15 GB per run): no pending job reads
# them and the queued runs did not fit the 100 GB reserve. Saving does not draw from any training RNG.
SAVES=$(python3 -c "import sys; n=int(sys.argv[1]); print(','.join(str(x) for x in sorted({x for x in (2000,4000,6000,8000) if x < n} | {n//2, n})))" "$STEPS")
# Pool: sentence-disjoint from dev / test (r9pool7 itself failed that check on 2026-12-09 and is not used).
# Free-space reserve (owner 2026-12-09): a run starts only if its checkpoints fit and 100 GB stay free.
need_gb() { local free; free=$(df --output=avail -BG "$R9" | tail -1 | tr -dc 0-9); if (( free < $1 + 100 )); then
  echo "free-space reserve: ${free} GB free, run needs about $1 GB + 100 GB reserve" >&2; exit 5; fi; }
need_gb $(( 5 * ($(tr ',' '\n' <<< "$SAVES" | wc -l) + 1) ))
# Rolling recovery state every 250 steps (one file, replaced; after the power cut of 2026-12-09), used only once
# its exact-resume smoke has passed on this machine; permanent milestones are unchanged by it.
ROLL=(); grep -q '"status": "ROLLING_OK"' "$R9/runs/ROLLING-SMOKE/results.json" 2>/dev/null && ROLL=(--rolling-every 250)
POOL=${POOL_OVERRIDE:-/home/gabriele/fable-upb-staging/data/r9pool7s}
if [[ -n "${POOL_OVERRIDE:-}" ]]; then   # fallback on the base corpus: admitted by its own historical audit
  export TRAIN_MANIFEST=$POOL/train.jsonl
  exec bash "$R9/v2/run_train.sh" "$R9/runs/$NAME" "$ARM" $RECIPE --steps "$STEPS" --save-every "$SAVES" --eval-every 500 --seed 20261209 "${ROLL[@]}" "$@"
fi
python3 -c "import json,sys; a=json.load(open(sys.argv[1])); sys.exit(0 if a['status']=='ADMITTED' else 1)" "$POOL/POOL_ADMISSION.json" \
  || { echo "pool not admitted: $POOL" >&2; exit 3; }
export TRAIN_MANIFEST=$POOL/train.jsonl
# Joint holdout: `--holdout-segments X` is applied here as a STRICT manifest filter (every row with any variant of
# X is removed; the trainer's own option keeps long / modified variants) and is not passed on.
ARGS=(); HOLD=""
while (( $# )); do
  if [[ "$1" == "--holdout-segments" ]]; then HOLD=$2; shift 2; else ARGS+=("$1"); shift; fi
done
set -- "${ARGS[@]}"
if [[ -n "$HOLD" ]]; then
  HM=$R9/panels/holdout/r9pool7s_no_$(printf '%s' "$HOLD" | od -An -tx1 | tr -d ' \n').jsonl
  python3 "$R9/v2/filter_holdout.py" "$TRAIN_MANIFEST" "$HOLD" "$HM"
  export TRAIN_MANIFEST=$HM
  mkdir -p "$R9/runs/$NAME"; cp "$HM.audit.json" "$R9/runs/$NAME/HOLDOUT.json"
fi
# shellcheck disable=SC2086
exec bash "$R9/v2/run_train.sh" "$R9/runs/$NAME" "$ARM" $RECIPE --steps "$STEPS" --save-every "$SAVES" --eval-every 500 --seed 20261209 "${ROLL[@]}" "$@"
