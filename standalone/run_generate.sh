#!/usr/bin/env bash
# Generation of a panel with the PINNED evaluator — the bytes every R9 / R10 readout used: this repository's commit
# 0e369e6, file scripts/eval_upb_native.py, sha256 e1108354…ed52f; it is written out of git and its hash checked on
# every call (the file at HEAD is a later, different revision) — with the campaign's inference contract (seed 11,
# true language id).
# usage: run_generate.sh OUT_DIR CHECKPOINT PANEL.jsonl CFG [evaluator options...]
set -euo pipefail
. "$(dirname "$0")/env.sh"
OUT=${1:?}; CKPT=${2:?}; PAN=${3:?}; CFG=${4:?}; shift 4
test -s "$CKPT"; test -s "$PAN"; test ! -e "$OUT/results.json"; mkdir -p "$(dirname "$OUT")" "$UPB_RUNTIME/pinned"
EVAL="$UPB_RUNTIME/pinned/eval_upb_native.e1108354.py"
[[ -s "$EVAL" ]] || { git -C "$UPB_REPO" show 0e369e6:scripts/eval_upb_native.py > "$EVAL.tmp" && mv "$EVAL.tmp" "$EVAL"; }
echo "e110835478202977f46a3df0de145ed0c021c6de0fe2dcd6cd17cccdbb4ed52f  $EVAL" | sha256sum -c --quiet
PYTHONPATH="$UPB_REPO${PYTHONPATH:+:$PYTHONPATH}" "$UPB_PY" "$EVAL" --checkpoint "$CKPT" --model-dir "$UPB_FOUNDATION" --cpe-root "$UPB_CPE_ROOT" \
  --pocket-root "$UPB_POCKET_ROOT" --phoneme-root "$UPB_PHONEME_ROOT" --manifest "$PAN" --out "$OUT" \
  --seed 11 --cfg "$CFG" --lang-mode true --unknown-language null --min-seconds 0 --max-seconds 30 --languages kab --per-language 100000 "$@"
{ echo "commit $(upb_commit)"; sha256sum "$EVAL" "$PAN" "$CKPT"; } > "$OUT/standalone_provenance.txt"
