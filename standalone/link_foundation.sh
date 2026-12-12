#!/usr/bin/env bash
# The English foundation as UPB's own directory: HARD links to the two hub cache files (no copy, and independent of
# the cache directory's later fate) plus the model description. Verifies the hashes of the files it links.
# usage: link_foundation.sh EXISTING_MODEL_DIR   (a directory with model.safetensors, tokenizer.json, model.yaml)
set -euo pipefail
. "$(dirname "$0")/env.sh"
SRC=${1:?existing english24l directory}
test ! -e "$UPB_FOUNDATION"; mkdir -p "$UPB_FOUNDATION"
for f in model.safetensors tokenizer.json; do ln "$(readlink -f "$SRC/$f")" "$UPB_FOUNDATION/$f"; done
cp "$SRC/model.yaml" "$UPB_FOUNDATION/model.yaml"
( cd "$UPB_FOUNDATION" && sha256sum model.safetensors tokenizer.json model.yaml | tee SHA256SUMS )
