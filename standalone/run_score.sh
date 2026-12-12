#!/usr/bin/env bash
# Probe scoring of a generation (CPU): the campaign's scoring stage from this checkout — conversion of the evaluator
# result, the pinned Kabyle pair-probe scorer (runtime/probe/kab_probe_score.py, sha256 c9eca6c9…; it reads the
# historical STIT tree and the calibrated probes by its own recorded paths) with the per-token export.
# usage: run_score.sh GEN_DIR LABEL CFG      -> GEN_DIR/../<name>_probe.json, <name>_tokens.jsonl
set -euo pipefail
. "$(dirname "$0")/env.sh"
GEN=${1:?}; LABEL=${2:?}; CFG=${3:?}
test -s "$GEN/results.json"; P="$(dirname "$GEN")/$(basename "$GEN")"
echo "c9eca6c9de04938e2b7b9fed3e968068150bf3de33eaa3d6a08759e495e0b8d9  $UPB_REPO/runtime/probe/kab_probe_score.py" | sha256sum -c --quiet
test -d "$UPB_STIT_HISTORICAL/stit"
COND="upb_true_cfg$("$UPB_PY" -c "print(f'{float($CFG):g}')")"
"$UPB_PY" "$UPB_REPO/experiments/r9/acq/acq_convert.py" kab "$GEN/results.json" "$GEN/probe_input.json" "$LABEL" "$COND"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
ulimit -v $((48*1024*1024))
nice -n 15 "$UPB_PY" "$UPB_REPO/runtime/probe/kab_probe_score.py" "$GEN/probe_input.json" "${P}_probe.json" \
  --manifest "$UPB_STAGE/run/kab1b/kab_train.jsonl" --manifest "$UPB_STAGE/run/kab1b/kab_eval.jsonl" --tokens-out "${P}_tokens.jsonl" > "${P}_probe.log" 2>&1
{ echo "commit $(upb_commit)"; sha256sum "$UPB_REPO/runtime/probe/kab_probe_score.py" "$UPB_REPO/runtime/probe/kab_probe.py" "$GEN/probe_input.json"; } > "${P}_score_provenance.txt"
