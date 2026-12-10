#!/usr/bin/env bash
# Preflight of the revision-3 acquisition trainer on a real parent (GPU, a few steps, small data):
#   1. every corrected path on at once (fixed loss weight, flow_diag-only twin margin on selected frames with voice
#      dropout, function-space anchor, history noise, flow-head scope): 6 steps straight;
#   2. the same run stopped at step 3 and resumed to 6: the final states must be bit-identical (exact resume);
#   3. contract checks on the outputs: no loss-weight tensor in the optimiser / EMA, the weight tensors of the
#      checkpoint equal the parent's (inert), telemetry carries the separate terms, group norms and clip statistics.
# usage: run_acq3_smoke.sh TAG PARENT_CKPT   -> runs/ACQ3-SMOKE-<TAG>{A,B}/, result in runs/ACQ3-SMOKE-<TAG>A/smoke.json
set -euo pipefail
TAG=${1:?}; PARENT=${2:?}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
OPTS=(--scope selective --selective-layers 0,1,23 --selective-modules flow_net,out_eos --steps 6 --save-every 3,6 --eval-every 3
      --max-donor-rows 200 --max-replay-rows 70 --replay-stratified --twin-weight 1.0 --twin-frame-frac 0.25
      --twin-pairs "q:k,k:q,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s" --anchor-z-weight 0.5 --anchor-eos-weight 0.2 --history-noise 0.15
      --voice-dropout 0.5 --warmup 2 --no-initial-save)
A=ACQ3-SMOKE-${TAG}A; B=ACQ3-SMOKE-${TAG}B
bash "$R9/v3/run_acq3_train.sh" "$A" "$PARENT" "${OPTS[@]}"
bash "$R9/v3/run_acq3_train.sh" "$B" "$PARENT" "${OPTS[@]}" --stop-at 3
bash "$R9/v3/run_acq3_train.sh" "$B" "$PARENT" "${OPTS[@]}" --resume "$R9/runs/$B/train/checkpoint_000003.pt"
CUDA_VISIBLE_DEVICES="" /home/gabriele/mynah-s2s/.venv-v2/bin/python - "$R9/runs/$A/train" "$R9/runs/$B/train" "$PARENT" <<'PY'
import json, sys, torch
a_dir, b_dir, parent = sys.argv[1:4]
a = torch.load(a_dir + "/checkpoint_000006.pt", map_location="cpu", weights_only=False)
b = torch.load(b_dir + "/checkpoint_000006.pt", map_location="cpu", weights_only=False)
p = torch.load(parent, map_location="cpu", weights_only=False)
diff = lambda x, y: max([float((x[k].double() - y[k].double()).abs().max()) for k in x] or [0.0])
checks = {
    "resume_model_max_abs_diff": diff(a["model"], b["model"]), "resume_cpe_max_abs_diff": diff(a["cpe"], b["cpe"]),
    "resume_ema_max_abs_diff": diff(a["ema"], b["ema"]),
    "loss_weight_in_ema": [k for k in a["ema"] if "w_s_t" in k],
    "loss_weight_keys_in_checkpoint": sorted(k for k in a["model"] if "w_s_t" in k),
    "loss_weight_changed_vs_parent": max(float((a["model"][k].double() - p["model"][k].double()).abs().max())
                                         for k in a["model"] if "w_s_t" in k),
    "optimizer_tensors": sum(len(g["params"]) for g in a["optimizer"]["param_groups"]),
}
tel = [json.loads(l) for l in open(a_dir + "/train_telemetry.jsonl")]
cfg = json.load(open(a_dir + "/config.json"))
need = {"flow_diag", "eos", "twin_gap", "twin_frames", "twin_dropped_voice", "anchor_z", "anchor_eos", "grad_norm_by_group", "clipping"}
checks["telemetry_missing"] = sorted(need - set(tel[-1]))
checks["groups_with_gradient"] = sorted(tel[-1]["grad_norm_by_group"])
checks["trainable_by_group"] = cfg["trainable_by_group"]
checks["flow_weight"] = cfg["flow_weight"]
checks["last_step_terms"] = {k: tel[-1].get(k) for k in ("flow", "flow_diag", "flow_distill", "eos", "twin_gap", "twin", "anchor_z", "anchor_eos", "twin_frames")}
prog = [json.loads(l) for l in open(a_dir + "/progress.jsonl")]
checks["dev_terms"] = prog[-1]
ok = (checks["resume_model_max_abs_diff"] == 0 and checks["resume_cpe_max_abs_diff"] == 0 and checks["resume_ema_max_abs_diff"] == 0
      and not checks["loss_weight_in_ema"] and checks["loss_weight_changed_vs_parent"] == 0 and not checks["telemetry_missing"]
      and "flow_objective" not in checks["groups_with_gradient"] and "flow_net" in checks["groups_with_gradient"]
      and set(checks["trainable_by_group"]) == {"flow_net", "layer_00", "layer_01", "layer_23", "out_eos", "upb_encoder"})
checks["status"] = "COMPLETE" if ok else "FAILED"
json.dump(checks, open(a_dir + "/../smoke.json", "w"), indent=1, default=str)
print(json.dumps(checks, indent=1, default=str))
sys.exit(0 if ok else 4)
PY
