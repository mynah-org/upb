#!/usr/bin/env bash
# Machine 1: fetch the finished generations of the arms made on machine 2 (ARM/gen_* with results.json), then run the
# CPU analysis of every listed arm. usage: collect.sh OUT_TAG ARM [ARM...]   (run inside tmux)
set -uo pipefail
TAG=${1:?}; shift
S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
X="$UPB_RUNTIME/exp/nc1"
for ARM in "$@"; do
  for PN in zx sx hx qx; do
    [[ -s "$X/$ARM/gen_$PN/results.json" ]] && continue
    if ssh -o BatchMode=yes "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$ARM/gen_$PN/results.json" 2>/dev/null; then
      mkdir -p "$X/$ARM"
      ssh -o BatchMode=yes "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$ARM && tar cf - gen_$PN" | tar xf - -C "$X/$ARM" && echo "fetched $ARM gen_$PN"
    fi
  done
done
exec bash "$(dirname "$0")/analyze.sh" "$TAG" "$@"
