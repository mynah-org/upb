#!/usr/bin/env bash
# Smoke of the rolling recovery checkpoint: 6 steps straight with a rolling state at step 3, a resume from that
# rolling state to step 6, and the same straight run a second time as the noise reference. The resumed run must
# be as close to the straight run as an identical rerun is (the criterion of run_smoke.sh, unchanged).
# usage: run_rolling_smoke.sh RUN_DIR ARM
set -euo pipefail
RUN=${1:?}; ARM=${2:?}
V2=/home/gabriele/fable-upb-staging/regression/upb_native_r9/v2
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
COMMON=(--steps 6 --save-every 6 --eval-every 6 --batch-size 4 --max-train-rows 96 --warmup 2)
bash "$V2/run_train.sh" "$RUN/first" "$ARM" "${COMMON[@]}" --rolling-every 3 --stop-at 4
test -s "$RUN/first/train/rolling_checkpoint.pt"
mkdir -p "$RUN/resumed/train"; cp "$RUN/first/train/rolling_checkpoint.pt" "$RUN/resumed/parent_rolling.pt"
bash "$V2/run_train.sh" "$RUN/resumed" "$ARM" "${COMMON[@]}" --rolling-every 3 --resume "$RUN/resumed/parent_rolling.pt"
bash "$V2/run_train.sh" "$RUN/straight" "$ARM" "${COMMON[@]}"
bash "$V2/run_train.sh" "$RUN/straight2" "$ARM" "${COMMON[@]}"
"$PY" "$V2/compare_checkpoints.py" "$RUN/straight/train/checkpoint_000006.pt" "$RUN/resumed/train/checkpoint_000006.pt" "$RUN/resume_check.json"
"$PY" "$V2/compare_checkpoints.py" "$RUN/straight/train/checkpoint_000006.pt" "$RUN/straight2/train/checkpoint_000006.pt" "$RUN/rerun_noise.json"
"$PY" - "$RUN" <<'PY'
import json, sys
run = sys.argv[1]
rc, noise = json.load(open(f"{run}/resume_check.json")), json.load(open(f"{run}/rerun_noise.json"))
idx = json.load(open(f"{run}/first/train/rolling_checkpoint.json"))
ok = bool(rc["sampler_equal"]) and rc["max_abs_diff"] <= 3 * max(noise["max_abs_diff"], 1e-7) and idx["step"] == 3
out = {"status": "ROLLING_OK" if ok else "ROLLING_DIVERGED", "rolling_step": idx["step"], "sampler_equal": rc["sampler_equal"],
       "resume_max_abs_diff": rc["max_abs_diff"], "rerun_noise_max_abs_diff": noise["max_abs_diff"]}
json.dump(out, open(f"{run}/results.json", "w"), indent=1); print(json.dumps(out))
sys.exit(0 if ok else 4)
PY
