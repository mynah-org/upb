#!/usr/bin/env bash
# End-to-end smoke of one arm: 6 steps straight, 3 + resume 3, tensor comparison, tiny free-running readout of
# raw and EMA weights. usage: run_smoke.sh RUN_DIR ARM
set -euo pipefail
RUN=${1:?}; ARM=${2:?}
V2=/home/gabriele/fable-upb-staging/regression/upb_native_r9/v2
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
COMMON=(--steps 6 --save-every 3,6 --eval-every 3 --batch-size 4 --max-train-rows 96 --warmup 2)
bash "$V2/run_train.sh" "$RUN/straight" "$ARM" "${COMMON[@]}"
bash "$V2/run_train.sh" "$RUN/first" "$ARM" "${COMMON[@]}" --stop-at 3
# the schedule depends on the total step count, so the resumed half must be told the same total
mkdir -p "$RUN/resumed/train"; cp "$RUN/first/train/checkpoint_000003.pt" "$RUN/resumed/parent_000003.pt"
bash "$V2/run_train.sh" "$RUN/resumed" "$ARM" "${COMMON[@]}" --resume "$RUN/resumed/parent_000003.pt"
"$PY" "$V2/compare_checkpoints.py" "$RUN/straight/train/checkpoint_000006.pt" "$RUN/resumed/train/checkpoint_000006.pt" "$RUN/resume_check.json"
# noise reference: the same straight run a second time (kernels are not bit-deterministic across processes)
bash "$V2/run_train.sh" "$RUN/straight2" "$ARM" "${COMMON[@]}"
"$PY" "$V2/compare_checkpoints.py" "$RUN/straight/train/checkpoint_000006.pt" "$RUN/straight2/train/checkpoint_000006.pt" "$RUN/rerun_noise.json"
PANEL=/home/gabriele/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl
for w in raw ema; do
  bash "$V2/run_eval.sh" "$RUN/eval_$w" "$RUN/straight/train/checkpoint_000006.pt" "$PANEL" --per-language 1 --seed 11 --cfg 1.0 --cfg 2.0 --unknown-language null --weights "$w" --expect-step 6
done
"$PY" - "$RUN" "$ARM" <<'PY'
import json, sys
run, arm = sys.argv[1:3]
rc = json.load(open(f"{run}/resume_check.json"))
noise = json.load(open(f"{run}/rerun_noise.json"))
tel = lambda d: {json.loads(l)["step"]: json.loads(l)["total"] for l in open(f"{run}/{d}/train/train_telemetry.jsonl")}
ls, lr, l2 = tel("straight"), tel("resumed"), tel("straight2")
post = [abs(ls[k] - lr[k]) for k in (4, 5, 6)]
ref = [abs(ls[k] - l2[k]) for k in (4, 5, 6)]
# Original criterion (bit-exact tensors) is kept in rc["status"]. Revised criterion: a resumed run must be as
# close to the straight run as an identical rerun is (same batches, noise and optimiser state), i.e. within
# 3x the rerun noise on tensors and on the first post-resume losses.
rc["rerun_noise_max_abs_diff"] = noise["max_abs_diff"]
rc["post_resume_loss_abs_diff"], rc["rerun_loss_abs_diff"] = post, ref
rc["revised_status"] = ("RESUME_EQUALS_RERUN" if rc["sampler_equal"]
                        and rc["max_abs_diff"] <= 3 * max(noise["max_abs_diff"], 1e-7)
                        and max(post) <= 3 * max(max(ref), 1e-4) else "RESUME_DIVERGED")
cfg = json.load(open(f"{run}/straight/train/config.json"))
hist = json.load(open(f"{run}/straight/train/results.json"))["history"]
ev = {w: json.load(open(f"{run}/eval_{w}/gen/results.json"))["contract"]["checks"] for w in ("raw", "ema")}
ok = (rc["status"] in ("EXACT", "CLOSE") or rc["revised_status"] == "RESUME_EQUALS_RERUN") and all(v == "PASS" or k == "training_source_identity" for c in ev.values() for k, v in c.items())
json.dump({"status": "SMOKE_OK" if ok else "SMOKE_FAILED", "arm": arm, "resume": rc, "eval_checks": ev,
           "encoder_parameters": cfg["trainable_encoder_parameters"], "featurization": cfg["featurization_train"],
           "dev": [h["dev"]["total"] for h in hist]}, open(f"{run}/results.json", "w"), indent=2)
print(open(f"{run}/results.json").read())
PY
