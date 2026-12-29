#!/usr/bin/env bash
# Execution-path validation of the restart after an interruption (audit D-07, second review step-0 resume and torn
# log), on the CPU where a straight run is bit-reproducible. The trainer is killed (exact PID, SIGKILL) at a chosen
# point and the SAME launcher command is issued again without --resume, as the queue does after a power cut. The
# recovered run must be bit-identical to the straight reference run of the CPU resume experiment (same options).
#   MID    killed after checkpoint 3 with later log lines present; a half-written line is then appended to the
#          telemetry (the torn write is simulated, the kill is real) -> continued from checkpoint 3
#   ZERO   run with the step-0 checkpoint, killed after it and before checkpoint 3 -> continued from step 0
#   NONE   killed before any checkpoint -> partial output moved aside, started again
#   DONE   the command issued again on the finished MID run -> refused (exit 6), nothing changed
# usage: run_acq3_cpu_powercut.sh TAG PARENT_CKPT REFERENCE_TRAIN_DIR -> runs/ACQ3-POWERCUT-<TAG>-{MID,ZERO,NONE}/,
#        verdict runs/ACQ3-POWERCUT-<TAG>-MID/powercut.json (status COMPLETE / FAILED)
set -uo pipefail
TAG=${1:?}; PARENT=${2:?}; REF=${3:?}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 TOKENIZERS_PARALLELISM=false
OPTS=(--device cpu --scope selective --selective-layers 0,1,23 --selective-modules flow_net,out_eos --steps 6 --save-every 3,6 --eval-every 3
      --max-donor-rows 40 --max-replay-rows 35 --max-dev-rows 8 --replay-stratified --twin-weight 1.0 --twin-frame-frac 0.25
      --twin-pairs "q:k,k:q,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s" --anchor-z-weight 0.5 --anchor-eos-weight 0.2 --history-noise 0.15
      --voice-dropout 0.5 --warmup 2)
P=ACQ3-POWERCUT-$TAG
for x in MID ZERO NONE; do test ! -e "$R9/runs/$P-$x" || { echo "$R9/runs/$P-$x exists" >&2; exit 6; }; done

interrupt() {   # NAME UNTIL_SHELL_TEST [launcher opts...]: start the run, kill the trainer when the test holds
  local name=$1 until=$2; shift 2
  nice -n 15 bash "$R9/v3/run_acq3_train.sh" "$name" "$PARENT" "${OPTS[@]}" "$@" > "$R9/runs/_powercut_$name.first.log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 3600); do
    if ! kill -0 "$pid" 2>/dev/null; then echo "$name: the run ended before the interruption point" >&2; return 1; fi
    if ( cd "$R9/runs/$name/train" 2>/dev/null && eval "$until" ); then kill -9 "$pid"; wait "$pid" 2>/dev/null; echo "$name: killed pid $pid"; return 0; fi
    sleep 1
  done
  kill -9 "$pid"; return 1
}
again() { local name=$1; shift; nice -n 15 bash "$R9/v3/run_acq3_train.sh" "$name" "$PARENT" "${OPTS[@]}" "$@" > "$R9/runs/_powercut_$name.second.log" 2>&1; }
steps_logged() { [[ -s train_telemetry.jsonl ]] && "$PY" -c "import json,sys; sys.exit(0 if max(json.loads(l)['step'] for l in open('train_telemetry.jsonl')) >= $1 else 1)" 2>/dev/null; }
export -f steps_logged; export PY

RC=0
# MID
interrupt "$P-MID" '[[ -s checkpoint_000003.pt ]] && steps_logged 4 && [[ ! -e checkpoint_000006.pt ]]' --no-initial-save || RC=1
printf '{"step": 5, "flow": 0.3' >> "$R9/runs/$P-MID/train/train_telemetry.jsonl"       # simulated torn append
again "$P-MID" --no-initial-save; MID_RC=$?
# ZERO
interrupt "$P-ZERO" '[[ -s checkpoint_000000.pt ]] && steps_logged 1 && [[ ! -e checkpoint_000003.pt ]]' || RC=1
again "$P-ZERO"; ZERO_RC=$?
# NONE
interrupt "$P-NONE" '[[ -s config.json ]] && [[ ! -e checkpoint_000003.pt ]]' --no-initial-save || RC=1
again "$P-NONE" --no-initial-save; NONE_RC=$?
# DONE
before=$(cd "$R9/runs/$P-MID/train" && sha256sum checkpoint_*.pt results.json train_telemetry.jsonl | sha256sum)
again "$P-MID" --no-initial-save; DONE_RC=$?
after=$(cd "$R9/runs/$P-MID/train" && sha256sum checkpoint_*.pt results.json train_telemetry.jsonl | sha256sum)

"$PY" - "$R9" "$P" "$REF" "$RC" "$MID_RC" "$ZERO_RC" "$NONE_RC" "$DONE_RC" "$before" "$after" <<'PY'
import glob, json, subprocess, sys
r9, p, ref, rc, mid_rc, zero_rc, none_rc, done_rc, before, after = sys.argv[1:11]
py = sys.executable
def cmp(name, *extra):
    out = subprocess.run([py, f"{r9}/v3/payload_compare.py", ref, f"{r9}/runs/{p}-{name}/train", "6", *extra], capture_output=True, text=True)
    try:
        return json.loads(out.stdout)
    except Exception:
        return {"identical": False, "error": (out.stdout + out.stderr)[-600:]}
cfg = lambda name: json.load(open(f"{r9}/runs/{p}-{name}/train/config.json"))  # noqa: E731
res = {"interruptions_ok": rc == "0", "second_launch_rc": {"MID": int(mid_rc), "ZERO": int(zero_rc), "NONE": int(none_rc), "DONE": int(done_rc)}}
res["MID"] = cmp("MID")
res["MID"]["resumed_from_step"] = [x["step"] for x in cfg("MID").get("resumes", [])]
res["MID"]["lines_set_aside"] = cfg("MID").get("resumes", [{}])[-1].get("log_lines_beyond_checkpoint_set_aside")
res["MID"]["torn_line_kept_aside"] = any('{"step": 5, "flow": 0.3' in open(f).read() for f in glob.glob(f"{r9}/runs/{p}-MID/train/train_telemetry.jsonl.after_step_*"))
res["ZERO"] = cmp("ZERO", "--ignore-config", "no_initial_save")
res["ZERO"]["resumed_from_step"] = [x["step"] for x in cfg("ZERO").get("resumes", [])]
res["NONE"] = cmp("NONE")
res["NONE"]["resumes"] = cfg("NONE").get("resumes", [])
res["NONE"]["partial_moved_aside"] = len(glob.glob(f"{r9}/runs/_moved_aside/{p}-NONE.train.partial_*")) == 1
res["DONE"] = {"refused_with_6": done_rc == "6", "untouched": before == after}
ok = (res["interruptions_ok"] and res["second_launch_rc"] == {"MID": 0, "ZERO": 0, "NONE": 0, "DONE": 6}
      and res["MID"]["identical"] and res["MID"]["resumed_from_step"] == [3] and res["MID"]["torn_line_kept_aside"]
      and (res["MID"]["lines_set_aside"] or {}).get("train_telemetry.jsonl", 0) >= 2
      and res["ZERO"]["identical"] and res["ZERO"]["resumed_from_step"] == [0]
      and res["NONE"]["identical"] and res["NONE"]["resumes"] == [] and res["NONE"]["partial_moved_aside"]
      and res["DONE"]["refused_with_6"] and res["DONE"]["untouched"])
res["status"] = "COMPLETE" if ok else "FAILED"
res["sources"] = cfg("MID").get("sources")
json.dump(res, open(f"{r9}/runs/{p}-MID/powercut.json", "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 4)
PY
