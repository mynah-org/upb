#!/usr/bin/env bash
# The canonical STIT for new work: a clone of the public repository at ONE recorded commit under the runtime root.
# The historical tree (UPB_STIT_HISTORICAL) is not touched: every R9 / R10 readout was scored with it.
# usage: install_stit.sh COMMIT
set -euo pipefail
. "$(dirname "$0")/env.sh"
C=${1:?commit}; D="$UPB_RUNTIME/stit/$C"
if [[ ! -d "$D" ]]; then git clone -q https://github.com/mynah-org/mynah-stit "$D.tmp"; git -C "$D.tmp" checkout -q "$C"; mv "$D.tmp" "$D"; fi
[[ "$(git -C "$D" rev-parse HEAD)" == "$C"* ]]
ln -sfn "$C" "$UPB_RUNTIME/stit/current"
echo "canonical STIT: $(git -C "$D" rev-parse HEAD)"
if [[ -d "$UPB_STIT_HISTORICAL" ]]; then
  same=0; diff=0; for f in $(cd "$UPB_STIT_HISTORICAL" && find stit -name '*.py' | sort); do
    if cmp -s "$UPB_STIT_HISTORICAL/$f" "$D/src/$f"; then same=$((same+1)); else diff=$((diff+1)); fi; done
  echo "historical tree vs canonical: $same files equal, $diff different or absent"
fi
