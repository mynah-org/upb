#!/usr/bin/env bash
# Queue-only launcher for the authorised fresh prosody anchors. The queue entry
# supplies the run, arm and receipt-backed manifests; recipe and budget-sensitive
# options are fixed here so A0/A1 cannot drift by command-line accident.
set -euo pipefail
. "$(dirname "$0")/../../standalone/env.sh"
RUN=${1:?run directory}; ARM=${2:?arm}; TRAIN=${3:?train manifest}; DEV=${4:?dev manifest}; RECEIPT=${5:?receipt}; BOUNDARY_MODE=${6:?none or typed}; shift 6
[[ $# -eq 0 ]] || { echo "unexpected prosody launcher arguments" >&2; exit 4; }
[[ "$ARM" == "hybrid_v3" ]] || { echo "prosody A0/A1 requires arm hybrid_v3" >&2; exit 4; }
[[ "$BOUNDARY_MODE" == "none" || "$BOUNDARY_MODE" == "typed" ]] || { echo "invalid boundary mode" >&2; exit 4; }
test -s "$TRAIN"; test -s "$DEV"; test -s "$RECEIPT"
[[ ! -e "$RUN/train" ]] || { echo "$RUN/train already exists; use a new run directory" >&2; exit 6; }
[[ -z "${UPB_TRIM_SILENCE:-}" ]] || { echo "UPB_TRIM_SILENCE must be unset for the matched prosody recipe" >&2; exit 4; }
export UPB_LEDGER="${UPB_LEDGER:-$UPB_REPO/reviews/20261214_prosody/AUDIT_LEDGER.json}"
. "$UPB_REPO/standalone/guards.sh"
STEPS=${UPB_PROSODY_STEPS-8000}
[[ "$STEPS" =~ ^[1-9][0-9]{0,8}$ ]] && (( STEPS <= 8000 )) || {
  echo "invalid UPB_PROSODY_STEPS=$STEPS (expected 1..8000)" >&2; exit 4;
}
GATE_STAGE=${UPB_GATE_STAGE:-PROSODY_A01}
RECIPE_STAGE=$GATE_STAGE
if (( STEPS < 8000 )); then RECIPE_STAGE="${GATE_STAGE}_SMOKE"; fi
upb_guard_gate "$RUN/guards" "$STEPS" "$GATE_STAGE" || exit 4
upb_need_free 100
upb_guard_budget "$RUN/guards" || exit 4
mkdir -p "$RUN"
H="$RUN/source_hashes.sha256"
sha256sum "$UPB_REPO"/upbn/*.py "$UPB_REPO"/runtime/cpe/neon_cpe/*.py "$UPB_REPO"/runtime/cpe/bin/train_cpe_distill.py \
  "$TRAIN" "$DEV" "$RECEIPT" "$UPB_FOUNDATION/model.safetensors" "$UPB_FOUNDATION/tokenizer.json" > "$H"
cat > "$RUN/recipe.txt" <<EOF
stage $RECIPE_STAGE
arm $ARM
steps $STEPS
batch_size 8
flow_batch_multiplier 1
seed 20261214
boundary_mode $BOUNDARY_MODE
boundary_receipt $RECEIPT
phonetic_word_boundaries true
EOF
set +e
"$UPB_PY" "$UPB_REPO/upbn/train.py" --arm "$ARM" --model-dir "$UPB_FOUNDATION" --pocket-root "$UPB_POCKET_ROOT" \
  --train-manifest "$TRAIN" --dev-manifest "$DEV" --languages en,it,hi,xh,yo,sw,cs --out "$RUN/train" \
  --steps "$STEPS" --batch-size 8 --accum 1 --flow-batch-multiplier 1 --text-dropout 0.2 --voice-dropout 0.2 \
  --lr-backbone 1e-5 --lr-encoder 5e-4 --lr-min-ratio 1.0 --warmup 200 --weight-decay 0 --ema-decay 0.999 \
  --eos-weight 0.1 --eval-every 500 --save-every 250,500,1000,2000,4000,6000,8000 --rolling-every 250 \
  --seed 20261214 --eval-seed 424242 --max-seconds 20 --prompt-seconds 5 --device cuda \
  --boundary-mode "$BOUNDARY_MODE" --boundary-receipt "$RECEIPT" --phonetic-word-boundaries --recipe prosody-a01-v1
RC=$?
"$UPB_PY" - "$RUN/results.json" "$RC" "$STEPS" "$ARM" "$BOUNDARY_MODE" <<'PY'
import json, sys
path, rc, steps, arm, mode = sys.argv[1:]
json.dump({"status": "COMPLETE" if int(rc) == 0 else "FAILED", "returncode": int(rc),
           "steps": int(steps), "arm": arm, "boundary_mode": mode}, open(path, "w"), indent=2)
open(path, "a").write("\n")
PY
exit "$RC"
