#!/usr/bin/env bash
# Generation of a panel with the PINNED evaluator — the bytes every R9 / R10 readout used: this repository's commit
# 0e369e6, file scripts/eval_upb_native.py, sha256 e1108354…ed52f; it is written out of git and its hash checked on
# every call (the file at HEAD is a later, different revision) — with the campaign's inference contract (seed 11,
# true language id).
# usage: run_generate.sh OUT_DIR CHECKPOINT PANEL.jsonl CFG [evaluator options...]
set -euo pipefail
. "$(dirname "$0")/env.sh"
OUT=${1:?}; CKPT=${2:?}; PAN=${3:?}; CFG=${4:?}; shift 4
. "$UPB_REPO/standalone/guards.sh"
test -s "$CKPT"; test -s "$PAN"; test ! -e "$OUT/results.json"; mkdir -p "$(dirname "$OUT")"
upb_guard_budget "$(dirname "$OUT")/guards_$(basename "$OUT")" || exit 4      # generation is a GPU stage: budget guard first
# The evaluator refuses a checkpoint whose recorded encoder source differs from the `upbn` package beside it. The
# campaign's deployed evaluator sat beside the encoder of commit 16ceef2 (the encoder every R9 / R10 parent and arm
# records); HEAD's encoder adds methods for the atomic arm. The bundle below reproduces the deployed layout from git:
# evaluator of 0e369e6 + `upbn` of UPB_EVAL_UPBN_REV (default 16ceef2). For a checkpoint trained with a later encoder
# set UPB_EVAL_UPBN_REV to that commit; the evaluator's own contract check decides, nothing is bypassed.
REV=${UPB_EVAL_UPBN_REV:-16ceef2}; B="$UPB_RUNTIME/pinned/eval_e1108354_upbn_$REV"; EVAL="$B/eval_upb_native.py"
if [[ ! -s "$B/.complete" ]]; then
  mkdir -p "$B/upbn"
  git -C "$UPB_REPO" show 0e369e6:scripts/eval_upb_native.py > "$EVAL"
  for f in $(git -C "$UPB_REPO" ls-tree --name-only "$REV" upbn/ | grep '\.py$'); do git -C "$UPB_REPO" show "$REV:$f" > "$B/$f"; done
  ( cd "$B" && sha256sum eval_upb_native.py upbn/*.py > SHA256SUMS ) && touch "$B/.complete"
fi
echo "e110835478202977f46a3df0de145ed0c021c6de0fe2dcd6cd17cccdbb4ed52f  $EVAL" | sha256sum -c --quiet
( cd "$B" && sha256sum -c --quiet SHA256SUMS )
"$UPB_PY" "$EVAL" --checkpoint "$CKPT" --model-dir "$UPB_FOUNDATION" --cpe-root "$UPB_CPE_ROOT" \
  --pocket-root "$UPB_POCKET_ROOT" --phoneme-root "$UPB_PHONEME_ROOT" --manifest "$PAN" --out "$OUT" \
  --seed 11 --cfg "$CFG" --lang-mode true --unknown-language null --min-seconds 0 --max-seconds 30 --languages kab --per-language 100000 "$@"
{ echo "commit $(upb_commit)"; echo "upbn_rev $REV"; sha256sum "$EVAL" "$B"/upbn/*.py "$PAN" "$CKPT"; } > "$OUT/standalone_provenance.txt"
