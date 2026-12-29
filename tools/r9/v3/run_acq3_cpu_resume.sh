#!/usr/bin/env bash
# Decides whether the resume differences of the GPU smoke (1e-7..1e-6) are GPU arithmetic or a state that is not
# restored: the smoke's three runs (straight A, stopped at 3 + resumed B, straight rerun C; every corrected path
# on) on the CPU, where the arithmetic is reproducible for a fixed thread count. Expected if the trainer restores
# everything: A == C bit for bit (the control: the CPU run is reproducible at all) AND A == B bit for bit, on model,
# encoder, EMA, every optimizer state tensor, every generator and the sampler. A == C with A != B is a resume
# defect. A != C makes the experiment inconclusive (not a pass).
# usage: run_acq3_cpu_resume.sh TAG PARENT_CKPT -> runs/ACQ3-CPURESUME-<TAG>{A,B,C}/, verdict in ...A/cpu_resume.json
set -euo pipefail
TAG=${1:?}; PARENT=${2:?}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 TOKENIZERS_PARALLELISM=false
OPTS=(--device cpu --scope selective --selective-layers 0,1,23 --selective-modules flow_net,out_eos --steps 6 --save-every 3,6 --eval-every 3
      --max-donor-rows 40 --max-replay-rows 35 --max-dev-rows 8 --replay-stratified --twin-weight 1.0 --twin-frame-frac 0.25
      --twin-pairs "q:k,k:q,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s" --anchor-z-weight 0.5 --anchor-eos-weight 0.2 --history-noise 0.15
      --voice-dropout 0.5 --warmup 2 --no-initial-save)
A=ACQ3-CPURESUME-${TAG}A; B=ACQ3-CPURESUME-${TAG}B; C=ACQ3-CPURESUME-${TAG}C
nice -n 15 bash "$R9/v3/run_acq3_train.sh" "$A" "$PARENT" "${OPTS[@]}"
nice -n 15 bash "$R9/v3/run_acq3_train.sh" "$B" "$PARENT" "${OPTS[@]}" --stop-at 3
nice -n 15 bash "$R9/v3/run_acq3_train.sh" "$B" "$PARENT" "${OPTS[@]}" --resume "$R9/runs/$B/train/checkpoint_000003.pt"
nice -n 15 bash "$R9/v3/run_acq3_train.sh" "$C" "$PARENT" "${OPTS[@]}"
nice -n 15 /home/gabriele/mynah-s2s/.venv-v2/bin/python - "$R9/runs/$A/train" "$R9/runs/$B/train" "$R9/runs/$C/train" <<'PY'
import json, sys, torch
a_dir, b_dir, c_dir = sys.argv[1:4]
L = lambda d, s: torch.load(f"{d}/checkpoint_{s:06d}.pt", map_location="cpu", weights_only=False)

def compare(x, y):
    """Largest absolute difference per part and exact equality of every non-float state."""
    out = {}
    for part in ("model", "cpe", "ema"):
        assert set(x[part]) == set(y[part]), part
        out[part] = max([float((x[part][k].double() - y[part][k].double()).abs().max()) for k in x[part]] or [0.0])
    sx, sy = x["optimizer"]["state"], y["optimizer"]["state"]
    assert set(sx) == set(sy)
    out["optimizer_state"] = max(float((sx[i][k].double() - sy[i][k].double()).abs().max()) if torch.is_tensor(sx[i][k]) else float(sx[i][k] != sy[i][k])
                                 for i in sx for k in sx[i])
    out["optimizer_groups_equal"] = [{k: v for k, v in g.items() if k != "params"} for g in x["optimizer"]["param_groups"]] == \
                                    [{k: v for k, v in g.items() if k != "params"} for g in y["optimizer"]["param_groups"]]
    out["rng_cpu_equal"] = torch.equal(x["rng_cpu"], y["rng_cpu"])
    out["rng_python_equal"] = x["rng_python"] == y["rng_python"]
    fx, fy = x.get("rng_flow"), y.get("rng_flow")
    out["rng_flow_equal"] = (fx is None) == (fy is None) and (fx is None or torch.equal(fx, fy))
    out["sampler_equal"] = json.dumps(x["acq_sampler"], sort_keys=True, default=str) == json.dumps(y["acq_sampler"], sort_keys=True, default=str)
    # the rest of the payload (second review 2026-12-10): step, encoder configuration, clip statistics, provenance,
    # optimiser parameter mapping, and the stored configuration except the fields that name the run or the resume
    canon = lambda v: json.dumps(v, sort_keys=True, default=str)  # noqa: E731
    run_only = ("out", "resume", "stop_at", "resumes")
    cfg = lambda c: {k: v for k, v in c["config"].items() if k not in run_only}  # noqa: E731
    out["payload_keys_equal"] = set(x) == set(y)
    out["rest_equal"] = {k: canon(x.get(k)) == canon(y.get(k)) for k in ("step", "schema", "cpe_config", "clip_stats", "parent", "completed_passes", "exposure_rows", "sampler_order", "sampler_pos")}
    out["config_differences"] = sorted(k for k in set(cfg(x)) | set(cfg(y)) if canon(cfg(x).get(k)) != canon(cfg(y).get(k)))
    out["optimizer_param_mapping_equal"] = [g["params"] for g in x["optimizer"]["param_groups"]] == [g["params"] for g in y["optimizer"]["param_groups"]]
    compared = {"model", "cpe", "ema", "optimizer", "rng_cpu", "rng_python", "rng_flow", "rng_cuda", "acq_sampler", "config", *out["rest_equal"]}
    out["payload_keys_not_compared"] = sorted(set(x) - compared)
    out["bit_identical"] = (all(out[k] == 0.0 for k in ("model", "cpe", "ema", "optimizer_state")) and out["optimizer_groups_equal"]
                            and out["rng_cpu_equal"] and out["rng_python_equal"] and out["rng_flow_equal"] and out["sampler_equal"]
                            and out["payload_keys_equal"] and all(out["rest_equal"].values()) and not out["config_differences"]
                            and out["optimizer_param_mapping_equal"] and not out["payload_keys_not_compared"])
    return out

tel = lambda d: [json.loads(l) for l in open(d + "/train_telemetry.jsonl")]
terms = None                                                 # every logged field except the wall clock
def tel_diff(x, y):
    x, y = {t["step"]: t for t in x}, {t["step"]: t for t in y}
    if set(x) != set(y):
        return {"steps_differ": [sorted(x), sorted(y)]}
    out = {}
    for k in sorted({k for t in list(x.values()) + list(y.values()) for k in t} - {"elapsed_s", "step"}):
        out[k] = 0.0 if all(json.dumps(x[s].get(k), sort_keys=True) == json.dumps(y[s].get(k), sort_keys=True) for s in x) else 1.0
    return out

res = {"device": "cpu", "threads": torch.get_num_threads(),
       "rerun_step3": compare(L(a_dir, 3), L(c_dir, 3)), "rerun_step6": compare(L(a_dir, 6), L(c_dir, 6)),
       "stopped_step3_vs_straight": compare(L(a_dir, 3), L(b_dir, 3)), "resume_step6": compare(L(a_dir, 6), L(b_dir, 6)),
       "telemetry_rerun": tel_diff(tel(a_dir), tel(c_dir)), "telemetry_resume": tel_diff(tel(a_dir), tel(b_dir)),
       "telemetry_steps": {"A": [t["step"] for t in tel(a_dir)], "B": [t["step"] for t in tel(b_dir)]}}
cfg_a, cfg_b = json.load(open(a_dir + "/config.json")), json.load(open(b_dir + "/config.json"))
res["provenance_kept_on_resume"] = cfg_a["parent"] == cfg_b["parent"] and len(cfg_b.get("resumes", [])) == 1
prog = lambda d: [json.loads(l) for l in open(d + "/progress.jsonl")]  # noqa: E731
res["progress_equal"] = prog(a_dir) == prog(b_dir)
reproducible = res["rerun_step3"]["bit_identical"] and res["rerun_step6"]["bit_identical"] and not any(res["telemetry_rerun"].values())
exact = (res["resume_step6"]["bit_identical"] and res["stopped_step3_vs_straight"]["bit_identical"]
         and not any(res["telemetry_resume"].values()) and res["provenance_kept_on_resume"] and res["progress_equal"])
res["verdict"] = ("INCONCLUSIVE_CPU_NOT_REPRODUCIBLE" if not reproducible else
                  "RESUME_BIT_EXACT_ON_CPU" if exact else "RESUME_DEFECT")
res["status"] = "COMPLETE" if res["verdict"] == "RESUME_BIT_EXACT_ON_CPU" else "FAILED"
json.dump(res, open(a_dir + "/../cpu_resume.json", "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if res["status"] == "COMPLETE" else 4)
PY
