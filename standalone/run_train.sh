#!/usr/bin/env bash
# Acquisition training (revision-3 trainer, upbn/acquire3.py) from THIS checkout with the configured paths.
# The same data, receipt and options contract as the campaign's run_acq3_train.sh; code and commit are recorded.
# usage: run_train.sh RUN_DIR PARENT_CHECKPOINT [acquire3 options...]     (RUN_DIR must not hold a finished run)
set -euo pipefail
. "$(dirname "$0")/env.sh"
RUN=${1:?}; PARENT=${2:?}; shift 2
test -s "$PARENT"; upb_need_free 25
RESUME=0; for x in "$@"; do [[ "$x" == --resume || "$x" == --resume=* ]] && RESUME=1; done
# without --resume a directory that already holds a result is never written again (a stopped run also writes one)
if (( ! RESUME )) && [[ -e "$RUN/train/results.json" ]]; then echo "$RUN/train holds a finished or stopped run (use --resume to continue it)" >&2; exit 6; fi
REPLAY=$UPB_STAGE/data/r9pool7s/train.jsonl
"$UPB_PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['status']=='ADMITTED' else 1)" "$UPB_STAGE/data/r9pool7s/POOL_ADMISSION.json"
mkdir -p "$RUN"
H="$RUN/source_hashes.sha256"; [[ -e "$H" ]] && H="$RUN/source_hashes.resume_$(date -u +%Y%m%dT%H%M%SZ).sha256"
sha256sum "$UPB_REPO"/upbn/*.py "$UPB_CPE_ROOT"/neon_cpe/*.py "$UPB_CPE_ROOT"/bin/train_cpe_distill.py "$PARENT" "$UPB_STAGE/run/kab1b/kab_train.jsonl" \
  "$UPB_STAGE/run/kab1b/kab_eval.jsonl" "$REPLAY" "$UPB_STAGE/data/mls23clean/dev.jsonl" "$UPB_FOUNDATION/model.safetensors" > "$H"
{ echo "commit $(upb_commit)"; echo "clean $(upb_clean && echo yes || echo NO)"; echo "python $UPB_PY"; } > "$RUN/standalone_provenance.txt"
[[ -e "$RUN/DONOR_RECEIPT.json" ]] || cp "$UPB_REPO/experiments/r9/v3/DONOR_RECEIPT.json" "$RUN/DONOR_RECEIPT.json"
exec "$UPB_PY" "$UPB_REPO/upbn/acquire3.py" --parent "$PARENT" --model-dir "$UPB_FOUNDATION" --pocket-root "$UPB_POCKET_ROOT" \
  --donor-manifest "$UPB_STAGE/run/kab1b/kab_train.jsonl" --donor-dev-manifest "$UPB_STAGE/run/kab1b/kab_eval.jsonl" --donor-language kab \
  --replay-manifest "$REPLAY" --replay-dev-manifest "$UPB_STAGE/data/mls23clean/dev.jsonl" --out "$RUN/train" "$@"
