#!/usr/bin/env bash
# One step of the standalone validation. usage: run.sh STEP TAG RESULT.json PARENT EXISTING_CKPT PREVIOUS_GEN_DIR CFG
# The step's output goes to RESULT's log; RESULT.json gets status COMPLETE or FAILED (what the queue worker reads).
set -uo pipefail
STEP=${1:?}; TAG=${2:?}; RES=${3:?}; PARENT=${4:?}; EXISTING=${5:?}; PREV=${6:?}; CFG=${7:?}
HERE=$(cd "$(dirname "$0")" && pwd); S=$(dirname "$HERE")
. "$S/env.sh" || exit 2
V="$UPB_RUNTIME/validation/$TAG"; mkdir -p "$V" "$(dirname "$RES")"; LOG="${RES%.json}.log"
OPTS=(--max-donor-rows 200 --max-replay-rows 70 --replay-stratified --warmup 2 --no-initial-save
      --twin-pairs "q:k,k:q,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s" --scope selective --selective-layers 0,1,23 --selective-modules flow_net,out_eos
      --steps 6 --save-every 3,6 --eval-every 3 --twin-weight 1.0 --twin-frame-frac 0.25 --anchor-z-weight 0.5 --anchor-eos-weight 0.2
      --history-noise 0.15 --voice-dropout 0.5)
aside() {   # an output directory left by a FAILED earlier attempt is moved aside (never deleted, never reused)
  local d="$1"; [[ -e "$d" ]] || return 0
  if [[ "$("$UPB_PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$d/results.json" 2>/dev/null)" == "COMPLETE" ]]; then return 0; fi
  mkdir -p "$V/_moved_aside"; mv "$d" "$V/_moved_aside/$(basename "$d").failed_$(date -u +%Y%m%dT%H%M%SZ)"
}
step() {
  set -e
  case "$STEP" in
    cpu-tests)      cd "$UPB_REPO"; CUDA_VISIBLE_DEVICES="" nice -n 10 "$UPB_PY" -m pytest tests -q -p no:cacheprovider ;;
    train-straight) bash "$S/run_train.sh" "$V/straight" "$PARENT" "${OPTS[@]}" ;;
    train-resume)   [[ -s "$V/resumed/train/checkpoint_000003.pt" ]] || bash "$S/run_train.sh" "$V/resumed" "$PARENT" "${OPTS[@]}" --stop-at 3
                    bash "$S/run_train.sh" "$V/resumed" "$PARENT" "${OPTS[@]}" --resume "$V/resumed/train/checkpoint_000003.pt" ;;
    check-smoke)    CUDA_VISIBLE_DEVICES="" "$UPB_PY" "$HERE/check_smoke.py" "$V/straight/train" "$V/resumed/train" "$PARENT" "$V/check_smoke.json" ;;
    eval-existing)  head -n 12 "$PREV/eval_manifest.jsonl" > "$V/panel12.jsonl"
                    aside "$V/gen_existing"
                    bash "$S/run_generate.sh" "$V/gen_existing" "$EXISTING" "$V/panel12.jsonl" "$CFG" ;;
    parity)         "$UPB_PY" "$HERE/compare_audio.py" "$V/gen_existing" "$PREV" "$V/parity_previous.json" ;;
    snapshot)       C="$V/straight/train/checkpoint_000006.pt"
                    [[ -s "$V/snapshot.pt" ]] || CUDA_VISIBLE_DEVICES="" "$UPB_PY" "$UPB_REPO/tools/storage/make_snapshot.py" make "$C" "$V/snapshot.pt"
                    CUDA_VISIBLE_DEVICES="" "$UPB_PY" "$UPB_REPO/tools/storage/make_snapshot.py" verify "$C" "$V/snapshot.pt"
                    head -n 4 "$V/panel12.jsonl" > "$V/panel4.jsonl"
                    aside "$V/gen_full"; aside "$V/gen_snapshot"
                    # the smoke was trained by THIS checkout: its checkpoint records this commit's encoder
                    UPB_EVAL_UPBN_REV=$(upb_commit) bash "$S/run_generate.sh" "$V/gen_full" "$C" "$V/panel4.jsonl" "$CFG"
                    UPB_EVAL_UPBN_REV=$(upb_commit) bash "$S/run_generate.sh" "$V/gen_snapshot" "$V/snapshot.pt" "$V/panel4.jsonl" "$CFG"
                    "$UPB_PY" "$HERE/compare_audio.py" "$V/gen_snapshot" "$V/gen_full" "$V/parity_snapshot.json" --require-identical ;;
    cleanup)        "$UPB_PY" "$HERE/cleanup.py" "$V" "$V/cleanup.json" ;;
    *) echo "unknown step $STEP" >&2; return 2 ;;
  esac
}
( step ) > "$LOG" 2>&1; rc=$?
python3 - "$RES" "$rc" "$LOG" "$STEP" "$(upb_commit)" <<'PY'
import json, sys
res, rc, log, step, commit = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
json.dump({"status": "COMPLETE" if rc == 0 else "FAILED", "step": step, "rc": rc, "commit": commit, "log": log, "log_tail": open(log, errors="ignore").read()[-1200:]}, open(res, "w"), indent=1)
PY
exit $rc
