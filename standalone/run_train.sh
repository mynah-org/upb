#!/usr/bin/env bash
# Acquisition training (acquisition trainer upbn/acquire3.py as it is in THIS checkout: revision 6 since 2026-12-12,
# which reproduces revision 5 bit for bit when its added options are off) with the configured paths.
# The same data, receipt and options contract as the campaign's run_acq3_train.sh; code and commit are recorded.
# usage: run_train.sh RUN_DIR PARENT_CHECKPOINT [acquire3 options...]     (RUN_DIR must not hold a finished run)
set -euo pipefail
. "$(dirname "$0")/env.sh"
RUN=${1:?}; PARENT=${2:?}; shift 2
. "$UPB_REPO/standalone/guards.sh"
# ORDER: every check that needs no machine state comes first (arguments, step count, donor settings, finished run,
# gate), then free space and the budget guard. A refusal therefore never depends on the disk or the peer.
upb_guard_args "$@" || exit 4                             # nothing the launcher sets may be overridden by the caller
if [[ -n "${UPB_DONOR_MANIFEST:-}${UPB_DONOR_DEV_MANIFEST:-}${UPB_DONOR_LANGUAGE:-}${UPB_DONOR_RECEIPT:-}" ]]; then      # all of them or none
  [[ -n "${UPB_DONOR_MANIFEST:-}" && -n "${UPB_DONOR_DEV_MANIFEST:-}" && -n "${UPB_DONOR_LANGUAGE:-}" && -n "${UPB_DONOR_RECEIPT:-}" ]] || { echo "refused: UPB_DONOR_MANIFEST, UPB_DONOR_DEV_MANIFEST, UPB_DONOR_LANGUAGE and UPB_DONOR_RECEIPT go together" >&2; exit 4; }
fi
# number of steps and checkpoint schedule of this call (the trainer's defaults: 1,000 steps, saves at 250, 500, 1000)
STEPS=1000; HAS_SAVE=0; args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in --steps) STEPS=${args[i+1]:-} ;; --steps=*) STEPS=${args[i]#--steps=} ;; --save-every|--save-every=*) HAS_SAVE=1 ;; esac
done
RESUME=0; for x in "$@"; do [[ "$x" == --resume || "$x" == --resume=* ]] && RESUME=1; done
for x in "$@"; do if [[ "$x" == --resume= ]]; then echo "refused: --resume= has no checkpoint" >&2; exit 4; fi; done
if [[ "${!#}" == --resume ]]; then echo "refused: --resume has no checkpoint" >&2; exit 4; fi      # the last word: nothing follows it
# without --resume a directory that already holds a result is never written again (a stopped run also writes one):
# checked BEFORE the guards, which write their records into the run directory
if (( ! RESUME )) && [[ -e "$RUN/train/results.json" ]]; then echo "$RUN/train holds a finished or stopped run (use --resume to continue it)" >&2; exit 6; fi
# the licence receipt of a donor set other than the default one: before the gate, the disk and the budget (third
# independent review: a missing or wrong receipt must not depend on machine state, nor leave gate and budget records)
if [[ -n "${UPB_DONOR_MANIFEST:-}" ]]; then
  upb_guard_donor "$UPB_DONOR_MANIFEST" "$UPB_DONOR_RECEIPT" "$RUN/guards" "$UPB_DONOR_DEV_MANIFEST" "$UPB_DONOR_LANGUAGE" || exit 4
else      # the DEFAULT donor set has a receipt too, and it is verified like any other (adversarial review of 2026-12-13:
  # the default path copied a record without a manifest hash and verified nothing)
  upb_guard_donor "$UPB_STAGE/run/kab1b/kab_train.jsonl" "$UPB_REPO/standalone/receipts/kab_default.json" "$RUN/guards" "$UPB_STAGE/run/kab1b/kab_eval.jsonl" kab || exit 4
fi
upb_guard_gate "$RUN/guards" "$STEPS" || exit 4          # more than a bounded smoke needs a passing ledger gate
test -s "$PARENT"; upb_need_free 25
upb_guard_budget "$RUN/guards" || exit 4                 # every GPU stage goes through the budget guard
# bounded retention by default: ONE full checkpoint, the final one, and none at step 0, unless the caller asks for
# a schedule (a long run that needs recovery points); after its evaluations the arm is reduced to a snapshot with
# standalone/retain.py
(( HAS_SAVE )) || set -- "$@" --save-every "$STEPS" --no-initial-save
REPLAY=${UPB_REPLAY_MANIFEST:-$UPB_STAGE/data/r9pool7s/train.jsonl}
test -s "$REPLAY" || { echo "replay manifest missing: $REPLAY" >&2; exit 4; }
# donor data: the Kabyle set of the campaign by default; another donor set (supervised track) through
# UPB_DONOR_MANIFEST / UPB_DONOR_DEV_MANIFEST / UPB_DONOR_LANGUAGE, and then ONLY with its receipt (UPB_DONOR_RECEIPT)
DONOR=${UPB_DONOR_MANIFEST:-$UPB_STAGE/run/kab1b/kab_train.jsonl}; DONOR_DEV=${UPB_DONOR_DEV_MANIFEST:-$UPB_STAGE/run/kab1b/kab_eval.jsonl}; DONOR_LANG=${UPB_DONOR_LANGUAGE:-kab}
test -s "$DONOR"; test -s "$DONOR_DEV"
"$UPB_PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['status']=='ADMITTED' else 1)" "$UPB_STAGE/data/r9pool7s/POOL_ADMISSION.json"
mkdir -p "$RUN"
H="$RUN/source_hashes.sha256"; [[ -e "$H" ]] && H="$RUN/source_hashes.resume_$(date -u +%Y%m%dT%H%M%SZ).sha256"
sha256sum "$UPB_REPO"/upbn/*.py "$UPB_CPE_ROOT"/neon_cpe/*.py "$UPB_CPE_ROOT"/bin/train_cpe_distill.py "$PARENT" "$DONOR" \
  "$DONOR_DEV" "$REPLAY" "$UPB_STAGE/data/mls23clean/dev.jsonl" "$UPB_FOUNDATION/model.safetensors" > "$H"
PV="$RUN/standalone_provenance.txt"; [[ -e "$PV" ]] && PV="$RUN/standalone_provenance.resume_$(date -u +%Y%m%dT%H%M%SZ).txt"      # a resume never rewrites the first record
{ echo "commit $(upb_commit)"; echo "clean $(upb_clean && echo yes || echo NO)"; echo "python $UPB_PY"; } > "$PV"
[[ -e "$RUN/DONOR_RECEIPT.json" ]] || cp "${UPB_DONOR_RECEIPT:-$UPB_REPO/standalone/receipts/kab_default.json}" "$RUN/DONOR_RECEIPT.json"
exec "$UPB_PY" "$UPB_REPO/upbn/acquire3.py" --parent "$PARENT" --model-dir "$UPB_FOUNDATION" --pocket-root "$UPB_POCKET_ROOT" \
  --donor-manifest "$DONOR" --donor-dev-manifest "$DONOR_DEV" --donor-language "$DONOR_LANG" \
  --replay-manifest "$REPLAY" --replay-dev-manifest "$UPB_STAGE/data/mls23clean/dev.jsonl" --out "$RUN/train" "$@"
