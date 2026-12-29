#!/usr/bin/env bash
# End-to-end generation smoke of the pinned evaluator on ONE checkpoint through an import root (a directory that
# holds the `neon_cpe` package of the evaluator's default root and the `upbn` package of the checkpoint's trainer
# revision), then the contract check (acq/eval_contract_check.py). The evaluator, the checkpoint and the panels are
# not modified: the checkpoint is hashed before and after. 8 rows of the standard Kabyle panel, seed 11.
# usage: run_eval_contract_smoke.sh OUT CHECKPOINT IMPORT_ROOT [extra evaluator options]   (refuses to overwrite)
set -euo pipefail
OUT=${1:?}; CKPT=${2:?}; ROOT=${3:?}; shift 3
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9; V2=$R9/v2; ACQ=$R9/acq
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
CFG=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('cfg', 2.0))" "$R9/runs/W1_SELECTION.json" 2>/dev/null || echo 2.0)
REF=$R9/runs/R10-FLAT-A4K/eval/kab/results.json
TRAIN=$(dirname "$CKPT"); IDX=${CKPT%.pt}.json
test -s "$CKPT"; test -s "$IDX"; test -s "$TRAIN/config.json"; test -s "$REF"; test -d "$ROOT/upbn"; test -d "$ROOT/neon_cpe"
test ! -e "$OUT"; mkdir -p "$OUT"
BEFORE=$(sha256sum "$CKPT" | cut -d' ' -f1)
sha256sum "$V2/eval_upb_native.py" "$ACQ/run_eval_contract_smoke.sh" "$ACQ/eval_contract_check.py" "$ROOT"/upbn/*.py "$R9/panels/acq/kab_eval.jsonl" > "$OUT/source_hashes.sha256"
rc=0
"$PY" "$V2/eval_upb_native.py" --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" --cpe-root "$ROOT" \
  --pocket-root "$REMOTE/upb-pocket-tts" --phoneme-root "$REMOTE/upb-remote" --manifest "$R9/panels/acq/kab_eval.jsonl" --out "$OUT/kab" \
  --seed 11 --cfg "$CFG" --lang-mode true --unknown-language null --min-seconds 0 --max-seconds 30 --languages kab --per-language 8 "$@" > "$OUT/eval.log" 2>&1 || rc=$?
AFTER=$(sha256sum "$CKPT" | cut -d' ' -f1)
if [[ $rc -ne 0 || ! -s "$OUT/kab/results.json" ]]; then
  tail -5 "$OUT/eval.log" >&2
  printf '{"schema": "upb-eval-contract-check/1", "status": "FAILED", "evaluator_rc": %s}\n' "$rc" > "$OUT/results.json"; exit 4
fi
python3 "$ACQ/eval_contract_check.py" "$OUT/kab/results.json" "$TRAIN/config.json" "$IDX" "$ROOT/upbn" "$REF" "$BEFORE" "$AFTER" "$OUT/results.json"
