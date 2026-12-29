#!/usr/bin/env bash
# Power cut after the LAST checkpoint and before results.json (audit D-08: resume at step == last step; item 9: the
# evaluation of a checkpointed step must not be lost). Real SIGKILL of the trainer (exact PID) on the CPU; the same
# launcher command is then issued again. Required: the second launch continues from the last checkpoint, runs no
# training step, writes the missing final evaluation and results.json (status COMPLETE), and the run is identical
# to the straight reference: checkpoint payload, telemetry, progress.
# usage: run_acq3_cpu_powercut_last.sh TAG PARENT_CKPT REFERENCE_TRAIN_DIR -> runs/ACQ3-POWERCUT-<TAG>-LAST/powercut_last.json
set -uo pipefail
TAG=${1:?}; PARENT=${2:?}; REF=${3:?}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 TOKENIZERS_PARALLELISM=false
OPTS=(--device cpu --scope selective --selective-layers 0,1,23 --selective-modules flow_net,out_eos --steps 6 --save-every 3,6 --eval-every 3
      --max-donor-rows 40 --max-replay-rows 35 --max-dev-rows 8 --replay-stratified --twin-weight 1.0 --twin-frame-frac 0.25
      --twin-pairs "q:k,k:q,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s" --anchor-z-weight 0.5 --anchor-eos-weight 0.2 --history-noise 0.15
      --voice-dropout 0.5 --warmup 2 --no-initial-save)
N=ACQ3-POWERCUT-$TAG-LAST; D=$R9/runs/$N/train
test ! -e "$R9/runs/$N" || { echo "$R9/runs/$N exists" >&2; exit 6; }
nice -n 15 bash "$R9/v3/run_acq3_train.sh" "$N" "$PARENT" "${OPTS[@]}" > "$R9/runs/_powercut_$N.first.log" 2>&1 &
pid=$!; KILLED=0
for _ in $(seq 1 72000); do
  kill -0 "$pid" 2>/dev/null || break
  if [[ -s "$D/checkpoint_000006.pt" && ! -e "$D/results.json" ]]; then kill -9 "$pid"; wait "$pid" 2>/dev/null; KILLED=1; break; fi
  sleep 0.05
done
PROGRESS_AT_KILL=$(wc -l < "$D/progress.jsonl" 2>/dev/null || echo 0); RESULTS_AT_KILL=$([[ -e "$D/results.json" ]] && echo 1 || echo 0)
nice -n 15 bash "$R9/v3/run_acq3_train.sh" "$N" "$PARENT" "${OPTS[@]}" > "$R9/runs/_powercut_$N.second.log" 2>&1; RC2=$?
"$PY" - "$R9" "$N" "$REF" "$KILLED" "$PROGRESS_AT_KILL" "$RESULTS_AT_KILL" "$RC2" <<'PY'
import json, subprocess, sys
r9, n, ref, killed, progress_at_kill, results_at_kill, rc2 = sys.argv[1:8]
d = f"{r9}/runs/{n}/train"
out = subprocess.run([sys.executable, f"{r9}/v3/payload_compare.py", ref, d, "6"], capture_output=True, text=True)
try:
    res = json.loads(out.stdout)
except Exception:
    res = {"identical": False, "error": (out.stdout + out.stderr)[-600:]}
cfg = json.load(open(f"{d}/config.json"))
try:
    results = json.load(open(f"{d}/results.json"))
except Exception:
    results = {}
ref_results = json.load(open(f"{ref}/results.json"))
strip = lambda h: [{k: v for k, v in x.items()} for x in h]  # noqa: E731
res.update({"killed_after_last_checkpoint_before_results": killed == "1" and results_at_kill == "0", "progress_lines_at_kill": int(progress_at_kill),
            "second_launch_rc": int(rc2), "resumed_from_step": [x["step"] for x in cfg.get("resumes", [])],
            "results_status": results.get("status"), "results_steps": results.get("steps"),
            "results_history_equal_to_reference": strip(results.get("history", [])) == strip(ref_results.get("history", [])),
            "final_evaluation_was_missing_at_kill": int(progress_at_kill) < len(ref_results.get("history", []))})
ok = (res["killed_after_last_checkpoint_before_results"] and res["second_launch_rc"] == 0 and res["resumed_from_step"] == [6]
      and res["identical"] and res["results_status"] == "COMPLETE" and res["results_steps"] == 6 and res["results_history_equal_to_reference"])
res["status"] = "COMPLETE" if ok else "FAILED"
res["sources"] = cfg.get("sources")
json.dump(res, open(f"{r9}/runs/{n}/powercut_last.json", "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 4)
PY
