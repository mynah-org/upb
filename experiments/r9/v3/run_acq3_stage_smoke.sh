#!/usr/bin/env bash
# Stage smoke: 2 training steps of every new option combination of a campaign stage on the real parent (GPU, small
# data), judged by stage_smoke_check.py. Required evidence of the stage's release gate in the audit ledger.
# usage: run_acq3_stage_smoke.sh STAGE PARENT_CKPT  -> runs/ACQ3-STAGE-<STAGE>-<CASE>/, verdict runs/AUDIT-EVIDENCE/stage_smoke_<STAGE>.json
set -euo pipefail
STAGE_ID=${1:?}; PARENT=${2:?}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
DATA=(--max-donor-rows 200 --max-replay-rows 70 --warmup 2 --no-initial-save --steps 2 --save-every 2 --eval-every 2 --parent-weights ema --flow-batch-multiplier 4 --max-dev-rows 16)
ANC=(--anchor-z-weight 0.5 --anchor-eos-weight 0.2)
declare -A OPTS EXPECT
case "$STAGE_ID" in
  C1) OPTS[A0ANC]="--scope joint --donor-share 0 --batch-size 4 ${ANC[*]}";  EXPECT[A0ANC]="joint,anchor,notwin"
      OPTS[A4KANC]="--scope joint --twin-weight 1.0 ${ANC[*]}";              EXPECT[A4KANC]="joint,anchor,twin" ;;
  C2) OPTS[HEAD]="--scope selective --selective-modules flow_net,out_eos --twin-weight 1.0 ${ANC[*]}"; EXPECT[HEAD]="head,anchor,twin"
      OPTS[BODY]="--scope joint --freeze-modules flow_net --twin-weight 1.0 ${ANC[*]}";                EXPECT[BODY]="nohead,anchor,twin"
      OPTS[NOSPK]="--scope joint --freeze-modules speaker_proj --twin-weight 1.0 ${ANC[*]}";           EXPECT[NOSPK]="nospk,anchor,twin" ;;
  *) echo "unknown stage $STAGE_ID" >&2; exit 2 ;;
esac
CASES=()
for c in "${!OPTS[@]}"; do
  N=ACQ3-STAGE-$STAGE_ID-$c
  test ! -e "$R9/runs/$N" || { echo "$R9/runs/$N exists" >&2; exit 6; }
  # shellcheck disable=SC2086
  bash "$R9/v3/run_acq3_train.sh" "$N" "$PARENT" "${DATA[@]}" ${OPTS[$c]}
  CASES+=("$c=$R9/runs/$N/train:${EXPECT[$c]}")
done
mkdir -p "$R9/runs/AUDIT-EVIDENCE"
CUDA_VISIBLE_DEVICES="" /home/gabriele/mynah-s2s/.venv-v2/bin/python "$R9/v3/stage_smoke_check.py" "$R9/runs/AUDIT-EVIDENCE/stage_smoke_$STAGE_ID.json" 2 "${CASES[@]}"
