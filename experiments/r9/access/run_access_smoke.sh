#!/usr/bin/env bash
# Operational gate of train_access.py on a tiny parent: 6 steps straight, identical rerun, 3 + resume 3, frozen
# backbone identity, evaluator contract. usage: run_access_smoke.sh RUN_DIR ARM PARENT_CKPT
set -euo pipefail
RUN=${1:?}; ARM=${2:?}; PARENT=${3:?}
STAGE=/home/gabriele/fable-upb-staging; R9=$STAGE/regression/upb_native_r9; V2=$R9/v2
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
LANGS=$("$PY" -c "import json,sys; print(','.join(json.load(open(sys.argv[1]))['languages']))" "$(dirname "$PARENT")/cpe_config.json")
t() { local out=$1; shift; "$PY" "$V2/upbn/train_access.py" --arm "$ARM" --backbone-from "$PARENT" \
  --model-dir "$STAGE/regression/upb_native/english24l" --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --train-manifest "$STAGE/data/mls23clean/train.jsonl" --dev-manifest "$STAGE/data/mls23clean/dev.jsonl" --languages "$LANGS" \
  --max-train-rows 96 --steps 6 --save-every 6 --eval-every 3 --warmup 2 --out "$out" "$@"; }
mkdir -p "$RUN"
t "$RUN/straight/train"; t "$RUN/rerun/train"; t "$RUN/first/train" --stop-at 3
t "$RUN/resumed/train" --resume "$RUN/first/train/checkpoint_000003.pt"
K=train/checkpoint_000006.pt
"$PY" "$V2/compare_checkpoints.py" "$RUN/straight/$K" "$RUN/rerun/$K" "$RUN/noise.json" > /dev/null
"$PY" "$V2/compare_checkpoints.py" "$RUN/straight/$K" "$RUN/resumed/$K" "$RUN/resume.json" > /dev/null
"$PY" "$V2/compare_checkpoints.py" "$RUN/straight/$K" "$PARENT" "$RUN/vs_parent.json" > /dev/null || true
bash "$V2/run_eval.sh" "$RUN/eval" "$RUN/straight/$K" "$R9/panels/panel_test8.jsonl" --per-language 1 --seed 11 --cfg 2.0 --unknown-language null --expect-step 6
"$PY" - "$RUN" <<'PY'
import json, sys
run = sys.argv[1]
j = lambda n: json.load(open(f"{run}/{n}.json"))
n, r, p = j("noise"), j("resume"), j("vs_parent")
checks = json.load(open(f"{run}/eval/gen/results.json"))["contract"]["checks"]
frozen = p["groups"]["model"]["max_abs_diff"] == 0.0
ok = frozen and r["sampler_equal"] and r["max_abs_diff"] <= 3 * max(n["max_abs_diff"], 1e-7) and all(v == "PASS" for v in checks.values())
json.dump({"status": "SMOKE_OK" if ok else "SMOKE_FAILED", "backbone_identical_to_parent": frozen, "rerun_noise": n["max_abs_diff"],
           "resume_max_abs_diff": r["max_abs_diff"], "resume_label": r["status"], "eval_checks": checks}, open(f"{run}/results.json", "w"), indent=1)
print(open(f"{run}/results.json").read())
PY
