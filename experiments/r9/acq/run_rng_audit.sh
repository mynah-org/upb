#!/usr/bin/env bash
# Trajectory-integrity audit of the revision-2 trainer and of donor admission (tiny runs, real model):
#  1. evaluation frequency must not change training: 6 steps with evaluations every 2, 3 and 6 steps;
#  2. donor admission (selective scope, twin margin + contrast invariance, EMA): 4 steps straight, an identical
#     rerun (noise reference), and 2 + resume 2.
# Criterion (unchanged from the trainer smoke): tensors within 3x the rerun noise and sampler state equal;
# the stricter historical labels EXACT / CLOSE / DIVERGED are reported next to it.
# usage: run_rng_audit.sh RUN_DIR ARM
set -euo pipefail
RUN=${1:?}; ARM=${2:?}
STAGE=/home/gabriele/fable-upb-staging; R9=$STAGE/regression/upb_native_r9; V2=$R9/v2
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
C=(--steps 6 --save-every 6 --batch-size 4 --max-train-rows 96 --warmup 2)
tr() { [[ -s "$1/train/results.json" ]] || bash "$V2/run_train.sh" "$@"; }   # idempotent on a bounded retry
for e in 2 3 6; do tr "$RUN/eval_every_$e" "$ARM" "${C[@]}" --eval-every "$e"; done
tr "$RUN/eval_every_3_rerun" "$ARM" "${C[@]}" --eval-every 3
# the 96-row parent knows only the languages of those rows: replay is restricted to them (fail-closed otherwise)
LANGS=$("$PY" -c "import json,sys; print(','.join(json.load(open(sys.argv[1]))['languages']))" "$RUN/eval_every_3/train/cpe_config.json")
cmp() { "$PY" "$V2/compare_checkpoints.py" "$1" "$2" "$3" > /dev/null; }
K=train/checkpoint_000006.pt
cmp "$RUN/eval_every_3/$K" "$RUN/eval_every_3_rerun/$K" "$RUN/noise_train.json"
cmp "$RUN/eval_every_3/$K" "$RUN/eval_every_2/$K" "$RUN/evalfreq_3_vs_2.json"
cmp "$RUN/eval_every_3/$K" "$RUN/eval_every_6/$K" "$RUN/evalfreq_3_vs_6.json"
acq() { # OUT extra...
  local out=$1; shift
  [[ -s "$out/results.json" && "$*" != *--resume* ]] && return 0
  "$PY" "$V2/upbn/acquire.py" --parent "$RUN/eval_every_3/$K" --model-dir "$STAGE/regression/upb_native/english24l" \
    --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
    --donor-manifest "$STAGE/run/kab1b/kab_train.jsonl" --donor-dev-manifest "$STAGE/run/kab1b/kab_eval.jsonl" --donor-language kab \
    --replay-manifest "$STAGE/data/mls23clean/train.jsonl" --replay-dev-manifest "$STAGE/data/mls23clean/dev.jsonl" \
    --scope selective --steps 4 --save-every 2,4 --eval-every 2 --max-donor-rows 300 --max-replay-rows 64 \
    --twin-weight 1.0 --dh-weight 1.0 --warmup 2 --replay-languages "$LANGS" --out "$out" "$@"
}
acq "$RUN/acq_straight/train"
acq "$RUN/acq_rerun/train"
acq "$RUN/acq_first/train" --stop-at 2
mkdir -p "$RUN/acq_resumed"; cp "$RUN/acq_first/train/checkpoint_000002.pt" "$RUN/acq_resumed/parent_000002.pt"
acq "$RUN/acq_resumed/train" --resume "$RUN/acq_resumed/parent_000002.pt"
A=train/checkpoint_000004.pt
cmp "$RUN/acq_straight/$A" "$RUN/acq_rerun/$A" "$RUN/noise_acq.json"
cmp "$RUN/acq_straight/$A" "$RUN/acq_resumed/$A" "$RUN/resume_acq.json"
"$PY" - "$RUN" "$ARM" <<'PY'
import json, sys
run, arm = sys.argv[1:3]
j = lambda n: json.load(open(f"{run}/{n}.json"))
tel = lambda d: [json.loads(l) for l in open(f"{run}/{d}/train/train_telemetry.jsonl")]
nt, na = j("noise_train"), j("noise_acq")
out = {"arm": arm, "rerun_noise_train": nt["max_abs_diff"], "rerun_noise_acq": na["max_abs_diff"], "checks": {}}
for name, ref in (("evalfreq_3_vs_2", nt), ("evalfreq_3_vs_6", nt), ("resume_acq", na)):
    c = j(name)
    out["checks"][name] = {"max_abs_diff": c["max_abs_diff"], "by_group": {g: v["max_abs_diff"] for g, v in c["groups"].items()},
                           "historical_label": c["status"],
                           "within_3x_rerun_noise": c["max_abs_diff"] <= 3 * max(ref["max_abs_diff"], 1e-7)}
s, r = tel("acq_straight"), tel("acq_resumed")
out["acq_post_resume_loss_abs_diff"] = [abs(a["loss"] - b["loss"]) for a in s for b in r if a["step"] == b["step"] and a["step"] > 2]
out["acq_terms_first_step"] = {k: s[0].get(k) for k in ("twin_gap", "twin", "dh", "dh_cos", "total")}
ok = all(c["within_3x_rerun_noise"] for c in out["checks"].values()) and max(out["acq_post_resume_loss_abs_diff"] or [1]) < 1e-4
out["status"] = "INTEGRITY_OK" if ok else "INTEGRITY_FAILED"
json.dump(out, open(f"{run}/results.json", "w"), indent=1)
print(json.dumps(out, indent=1))
PY
