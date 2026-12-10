#!/usr/bin/env bash
# Preflight of the revision-3 acquisition trainer on a real parent (GPU, a few steps, small data). Verdict by
# v3/smoke_check.py (version 2, after the implementation audit of 2026-12-10); its docstring states the criteria.
#   A   every corrected path on at once (fixed loss weight, flow_diag-only twin margin on selected frames with voice
#       dropout, function-space anchor, history noise, selective scope with the flow head): 6 steps straight
#   B   the same run stopped at step 3 and resumed to 6
#   C1, C2  two more straight runs of A: run-to-run GPU arithmetic, the reference for the resume differences
#   J   joint scope with the twin margin on every frame, 2 steps: the code path of the bridge arm
#   Z   joint scope without donor rows, batch 4, 2 steps: the code path of the bridge's replay-only control
# History of this check (all verdicts kept in the queue entries): 11:06 trainer defect (anchor teacher); 11:26
# bit-exact condition failed on GPU arithmetic and a wrong loss-weight comparison; 11:31 criterion transcribed
# incompletely; version 2 replaces the comparison of a truncated generator string, drops the "within 1e-4" branch
# and checks that the corrected paths are active. Bit-exact resume is decided on the CPU (run_acq3_cpu_resume.sh).
# usage: run_acq3_smoke.sh TAG PARENT_CKPT -> runs/ACQ3-SMOKE-<TAG>{A,B,C1,C2,J,Z}/, result in ...A/smoke.json
set -euo pipefail
TAG=${1:?}; PARENT=${2:?}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
DATA=(--max-donor-rows 200 --max-replay-rows 70 --replay-stratified --warmup 2 --no-initial-save
      --twin-pairs "q:k,k:q,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s")
OPTS=("${DATA[@]}" --scope selective --selective-layers 0,1,23 --selective-modules flow_net,out_eos --steps 6 --save-every 3,6
      --eval-every 3 --twin-weight 1.0 --twin-frame-frac 0.25 --anchor-z-weight 0.5 --anchor-eos-weight 0.2
      --history-noise 0.15 --voice-dropout 0.5)
P=ACQ3-SMOKE-${TAG}
for x in A B C1 C2 J Z; do test ! -e "$R9/runs/$P$x" || { echo "$R9/runs/$P$x exists" >&2; exit 6; }; done
bash "$R9/v3/run_acq3_train.sh" "${P}A" "$PARENT" "${OPTS[@]}"
bash "$R9/v3/run_acq3_train.sh" "${P}B" "$PARENT" "${OPTS[@]}" --stop-at 3
bash "$R9/v3/run_acq3_train.sh" "${P}B" "$PARENT" "${OPTS[@]}" --resume "$R9/runs/${P}B/train/checkpoint_000003.pt"
bash "$R9/v3/run_acq3_train.sh" "${P}C1" "$PARENT" "${OPTS[@]}"
bash "$R9/v3/run_acq3_train.sh" "${P}C2" "$PARENT" "${OPTS[@]}"
bash "$R9/v3/run_acq3_train.sh" "${P}J" "$PARENT" "${DATA[@]}" --scope joint --steps 2 --save-every 2 --eval-every 2 \
  --twin-weight 1.0 --flow-batch-multiplier 4
bash "$R9/v3/run_acq3_train.sh" "${P}Z" "$PARENT" "${DATA[@]}" --scope joint --steps 2 --save-every 2 --eval-every 2 \
  --donor-share 0 --batch-size 4 --flow-batch-multiplier 4
T() { echo "$R9/runs/$P$1/train"; }
CUDA_VISIBLE_DEVICES="" /home/gabriele/mynah-s2s/.venv-v2/bin/python "$R9/v3/smoke_check.py" \
  "$(T A)" "$(T B)" "$PARENT" "$(T C1)" "$(T C2)" "$(T J)" "$(T Z)"
