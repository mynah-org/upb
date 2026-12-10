#!/usr/bin/env bash
# Stage smoke: 2 training steps of every new option combination of a campaign stage on the real parent (GPU, small
# data), judged by stage_smoke_check.py. Required evidence of the stage's release gate in the audit ledger.
# usage: run_acq3_stage_smoke.sh STAGE PARENT_CKPT [TAG] -> runs/ACQ3-STAGE-<STAGE><TAG>-<CASE>/, verdict runs/AUDIT-EVIDENCE/stage_smoke_<STAGE><TAG>.json
set -euo pipefail
STAGE_ID=${1:?}; PARENT=${2:?}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
ANC=(--anchor-z-weight 0.5 --anchor-eos-weight 0.2)
declare -A OPTS EXPECT PARENT_OF
ORDER=()
SYM="q:k,k:q,ħ:h,h:ħ,ðˤ:ð,ð:ðˤ,zˤ:z,z:zˤ,tˤ:t,t:tˤ,sˤ:s,s:sˤ,rˤ:r,r:rˤ"
NOZ="q:k,ħ:h,ðˤ:ð,tˤ:t,sˤ:s,rˤ:r"
add() { ORDER+=("$1"); OPTS[$1]=$2; EXPECT[$1]=$3; PARENT_OF[$1]=${4:-$PARENT}; }
case "$STAGE_ID" in
  C1)  add A0ANC  "--scope joint --donor-share 0 --batch-size 4 ${ANC[*]}"  "joint,anchor,notwin"
       add A4KANC "--scope joint --twin-weight 1.0 ${ANC[*]}"               "joint,anchor,twin" ;;
  C2)  add HEAD   "--scope selective --selective-modules flow_net,out_eos --twin-weight 1.0"  "head,noanchor,twin"
       add BODY   "--scope joint --freeze-modules flow_net --twin-weight 1.0"                 "nohead,noanchor,twin"
       add NOSPK  "--scope joint --freeze-modules speaker_proj --twin-weight 1.0"             "nospk,noanchor,twin" ;;
  C3)  add SYM    "--scope joint --twin-weight 1.0 --twin-pairs $SYM"        "joint,noanchor,twin,sympairs"
       add LOC    "--scope joint --twin-weight 1.0 --twin-frame-frac 0.25"   "joint,noanchor,twin,local" ;;
  C4)  add HN0    "--scope joint --donor-share 0 --batch-size 4"                        "joint,noanchor,notwin"
       add HN15   "--scope joint --donor-share 0 --batch-size 4 --history-noise 0.15"   "joint,noanchor,notwin,histnoise,noisechanges@HN0" ;;
  C5)  # PARENT here is the acquisition checkpoint to consolidate (raw weights, the donor language already known)
       add CONS   "--scope joint --twin-weight 1.0 --allow-existing-language --donor-voice-dropout 0.8 ${ANC[*]}"  "joint,anchor,twin,knownlang,dvd" ;;
  C6Z) add XZ     "--scope joint --twin-weight 1.0 --exclude-donor-segments zˤ --twin-pairs $NOZ"   "joint,noanchor,twin,excluded" ;;
  C6S) # composition control on another encoder (PARENT = its parent): the seen reference and the held-out arm
       add A4K    "--scope joint --twin-weight 1.0"                                                  "joint,noanchor,twin"
       add XZ     "--scope joint --twin-weight 1.0 --exclude-donor-segments zˤ --twin-pairs $NOZ"   "joint,noanchor,twin,excluded" ;;
  C5B) # acquisition with the donor rows' voice dropped (no anchor, donor language new to the parent)
       add DVD    "--scope joint --twin-weight 1.0 --donor-voice-dropout 0.8"                        "joint,noanchor,twin,dvd" ;;
  C4D) # revision 4 only (the contrast pass of revision 3 has no history noise): donor arm with history noise and its clean reference
       add REF    "--scope joint --twin-weight 1.0"                         "joint,noanchor,twin,twinclean"
       add HN     "--scope joint --twin-weight 1.0 --history-noise 0.15"    "joint,noanchor,twin,histnoise,twinnoise,noisechanges@REF" ;;
  C6A) # revision 5 only, PARENT = the atomic parent: composition control with its vocabulary extended by the donor segments used
       add A4K    "--scope joint --twin-weight 1.0 --atomic-add-donor-segments"                                                  "joint,noanchor,twin,atomicext"
       add XZ     "--scope joint --twin-weight 1.0 --exclude-donor-segments zˤ --twin-pairs $NOZ --atomic-add-donor-segments"   "joint,noanchor,twin,excluded,atomicext" ;;
  *) echo "unknown stage $STAGE_ID" >&2; exit 2 ;;
esac
WEIGHTS=ema; [[ "$STAGE_ID" == C5 ]] && WEIGHTS=raw
DATA=(--max-donor-rows 200 --max-replay-rows 70 --warmup 2 --no-initial-save --steps 2 --save-every 2 --eval-every 2 --parent-weights "$WEIGHTS" --flow-batch-multiplier 4 --max-dev-rows 16)
TAG=${3:-}                                   # optional suffix for a second parent of the same stage (e.g. C6Z on the hybrid parent)
CASES=()
for c in "${ORDER[@]}"; do
  N=ACQ3-STAGE-$STAGE_ID$TAG-$c
  test ! -e "$R9/runs/$N" || { echo "$R9/runs/$N exists" >&2; exit 6; }
  # shellcheck disable=SC2086
  bash "$R9/v3/run_acq3_train.sh" "$N" "${PARENT_OF[$c]}" "${DATA[@]}" ${OPTS[$c]}
  CASES+=("$c=$R9/runs/$N/train:${EXPECT[$c]}")
done
mkdir -p "$R9/runs/AUDIT-EVIDENCE"
RC=0
CUDA_VISIBLE_DEVICES="" /home/gabriele/mynah-s2s/.venv-v2/bin/python "$R9/v3/stage_smoke_check.py" "$R9/runs/AUDIT-EVIDENCE/stage_smoke_$STAGE_ID$TAG.json" 2 "${CASES[@]}" || RC=$?
# Retention (owner 2026-12-10): a PASSED stage smoke keeps what reproduces and documents it (configuration, telemetry,
# results, logs, source hashes, the checkpoint index with its sha256, the verdict) and not the multi-GB checkpoint copy
# of a 2-step run. A FAILED smoke keeps everything for the diagnosis.
if (( RC == 0 )); then
  for c in "${ORDER[@]}"; do
    D=$R9/runs/ACQ3-STAGE-$STAGE_ID$TAG-$c/train
    for f in "$D"/checkpoint_*.pt; do
      [[ -f "$f" && -s "${f%.pt}.json" ]] || continue          # only a checkpoint whose index (digest) exists
      echo "$(date -u +%FT%TZ) removed after the passed verdict: $(basename "$f") $(stat -c %s "$f") bytes, sha256 in $(basename "${f%.pt}.json")" >> "$D/RETENTION.txt"
      rm -f "$f"
    done
  done
fi
exit $RC
