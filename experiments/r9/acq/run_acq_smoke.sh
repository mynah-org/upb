#!/usr/bin/env bash
# Operational smoke of donor admission on a tiny parent (a trainer-smoke checkpoint): 4 steps with twin margin and
# contrast invariance on, then the complete readout chain on a handful of rows. usage: run_acq_smoke.sh RUN_DIR PARENT_CKPT
set -euo pipefail
RUN=${1:?}; PARENT=${2:?}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
NAME="ACQ-SMOKE-$(basename "$RUN")"
mkdir -p "$RUN"
python3 "$R9/acq/acq_panels.py" "$R9/panels/acq" | tee "$RUN/panels.json"
bash "$R9/acq/run_acq_train.sh" "$NAME" "$PARENT" --scope selective --steps 4 --save-every 2,4 --eval-every 2 \
  --max-donor-rows 400 --max-replay-rows 64 --twin-weight 1.0 --dh-weight 1.0 --warmup 2 \
  --replay-languages "$(python3 -c "import json,sys; print(','.join(json.load(open(sys.argv[1]))['languages']))" "$(dirname "$PARENT")/cpe_config.json")"
python3 - "$R9/runs/$NAME/train" <<'PY'
import json, sys
for l in open(sys.argv[1] + "/train_telemetry.jsonl"):
    r = json.loads(l); print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items() if k in ("step", "total", "twin_gap", "twin", "dh", "dh_cos", "loss")})
PY
bash "$R9/acq/run_acq_eval.sh" "$RUN/eval" "$R9/runs/$NAME/train/checkpoint_000004.pt" smoke 6 --per-language 4
cp "$RUN/eval/results.json" "$RUN/results.json"
