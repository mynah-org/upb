#!/usr/bin/env bash
# One step of the standalone validation. usage: run.sh STEP TAG RESULT.json PARENT EXISTING_CKPT PREVIOUS_GEN_DIR CFG
# Second set (the execution contract): guards-refuse, train-default, retain, score, cleanup. Third: train-gated, cleanup.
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
export UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.05}       # each validation GPU step is a few minutes
refused() {   # the command must FAIL and must not create its run directory
  local dir="$1"; shift
  if "$@" > "$V/refusal.last.log" 2>&1; then echo "NOT REFUSED: $*"; return 1; fi
  if [[ -e "$dir/train" ]]; then echo "a refused call created $dir/train"; return 1; fi
  echo "refused as required: $(tail -1 "$V/refusal.last.log")"
}
step() {
  set -e
  case "$STEP" in
    guards-refuse)  # a GPU launcher cannot run without its safeguards
                    refused "$V/r1" env -u UPB_STAGE_ESTIMATE_H bash "$S/run_train.sh" "$V/r1" "$PARENT" "${OPTS[@]}"
                    refused "$V/r2" env UPB_STAGE_ESTIMATE_H=500 bash "$S/run_train.sh" "$V/r2" "$PARENT" "${OPTS[@]}"
                    refused "$V/r3" env -u UPB_GATE_RESULT bash "$S/run_train.sh" "$V/r3" "$PARENT" "${OPTS[@]}" --steps 50
                    echo '{"status": "COMPLETE", "evidence_checked": true, "ledger_sha256": "0000", "generated_at": "'"$(date -u +%FT%TZ)"'", "stage": "X"}' > "$V/foreign_gate.json"
                    refused "$V/r4" env UPB_GATE_RESULT="$V/foreign_gate.json" bash "$S/run_train.sh" "$V/r4" "$PARENT" "${OPTS[@]}" --steps 50
                    refused "$V/r5" env -u UPB_STAGE_ESTIMATE_H bash "$S/run_generate.sh" "$V/r5" "$EXISTING" "$PREV/eval_manifest.jsonl" "$CFG" ;;
    train-default)  # no checkpoint schedule given: the launcher keeps ONE full checkpoint, the final one
                    D=(); skip=0; for x in "${OPTS[@]}"; do if (( skip )); then skip=0; continue; fi; if [[ "$x" == --save-every ]]; then skip=1; continue; fi; D+=("$x"); done
                    bash "$S/run_train.sh" "$V/default" "$PARENT" "${D[@]}"
                    [[ "$(ls "$V/default/train"/checkpoint_*.pt | wc -l)" == 1 && -s "$V/default/train/checkpoint_000006.pt" ]] ;;
    retain)         CUDA_VISIBLE_DEVICES="" "$UPB_PY" "$S/retain.py" "$V/default/train" "$UPB_RUNTIME/queues/standalone.json" "$UPB_CAMPAIGN_QUEUE" --remove-full
                    [[ ! -e "$V/default/train/checkpoint_000006.pt" && -s "$V/default/train/snapshot_000006.pt" && -s "$V/default/train/retention.json" ]]
                    CUDA_VISIBLE_DEVICES="" "$UPB_PY" "$UPB_REPO/tools/storage/make_snapshot.py" check "$V/default/train/snapshot_000006.pt" > "$V/snapshot_check.json"
                    head -n 4 "$PREV/eval_manifest.jsonl" > "$V/panel4.jsonl"; aside "$V/gen_retained"
                    UPB_EVAL_UPBN_REV=$(upb_commit) bash "$S/run_generate.sh" "$V/gen_retained" "$V/default/train/snapshot_000006.pt" "$V/panel4.jsonl" "$CFG" ;;
    score)          head -n 12 "$PREV/eval_manifest.jsonl" > "$V/panel12.jsonl"; aside "$V/gen_existing"
                    bash "$S/run_generate.sh" "$V/gen_existing" "$EXISTING" "$V/panel12.jsonl" "$CFG"
                    "$UPB_PY" "$HERE/compare_audio.py" "$V/gen_existing" "$PREV" "$V/parity_previous.json" --require-identical
                    bash "$S/run_score.sh" "$V/gen_existing" VALIDATION "$CFG"
                    "$UPB_PY" "$HERE/compare_tokens.py" "$V/gen_existing_tokens.jsonl" "$(dirname "$PREV")/kab_tokens.jsonl" "$V/parity_tokens.json" ;;
    train-gated)    # beyond a bounded smoke: a REAL gate of the stage, made from the installed ledger; a passing gate of a
                    # stage bound to another trainer revision must be refused
                    R9ROOT=$(dirname "$(dirname "$UPB_LEDGER")"); TS=$(date -u +%Y%m%dT%H%M%SZ); A="$UPB_REPO/experiments/r9/v3/audit_ledger.py"
                    D=(); skip=0; for x in "${OPTS[@]}"; do if (( skip )); then skip=0; continue; fi; if [[ "$x" == --save-every ]]; then skip=1; continue; fi; D+=("$x"); done
                    "$UPB_PY" "$A" gate "$UPB_LEDGER" "${UPB_GATE_OTHER_STAGE:-XZS}" "$V/gate_other.$TS.json" --evidence-root "$R9ROOT" ${UPB_GATE_WORKER:+--worker "$UPB_GATE_WORKER"} > /dev/null
                    refused "$V/g_other" env UPB_GATE_RESULT="$V/gate_other.$TS.json" UPB_GATE_STAGE="${UPB_GATE_OTHER_STAGE:-XZS}" bash "$S/run_train.sh" "$V/g_other" "$PARENT" "${D[@]}" --steps 12
                    grep -q "is not revision" "$V/refusal.last.log"
                    "$UPB_PY" "$A" gate "$UPB_LEDGER" "${UPB_GATE_STAGE:-NC1}" "$V/gate_stage.$TS.json" --evidence-root "$R9ROOT" ${UPB_GATE_WORKER:+--worker "$UPB_GATE_WORKER"} > /dev/null
                    aside "$V/gated"
                    UPB_GATE_RESULT="$V/gate_stage.$TS.json" UPB_GATE_STAGE="${UPB_GATE_STAGE:-NC1}" bash "$S/run_train.sh" "$V/gated" "$PARENT" "${D[@]}" --steps 12
                    [[ "$(ls "$V/gated/train"/checkpoint_*.pt | wc -l)" == 1 && -s "$V/gated/train/checkpoint_000012.pt" ]]
                    grep -q "stage ${UPB_GATE_STAGE:-NC1}, trainer revision r5" "$V/gated/guards/gate.txt"; cat "$V/gated/guards/gate.txt" ;;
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
