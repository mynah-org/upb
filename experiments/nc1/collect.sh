#!/usr/bin/env bash
# Machine 1: fetch the finished generations of the arms made on machine 2 (ARM/gen_* with results.json), then run the
# CPU analysis of every listed arm. usage: collect.sh OUT_TAG ARM [ARM...]   (run inside tmux)
set -uo pipefail
TAG=${1:?}; shift
S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
X="$UPB_RUNTIME/exp/nc1"; . "$(dirname "$0")/fetch.sh"
ERR=0
for ARM in "$@"; do
  for PN in zx sx hx qx; do
    upb_fetch "$ARM" "gen_$PN"; (( $? == 2 )) && ERR=1
  done
done
(( ERR )) && echo "WARNING: at least one transfer failed: the tables below are made without it (see the messages above)"
bash "$(dirname "$0")/analyze.sh" "$TAG" "$@"; RC=$?
(( ERR )) && exit 3
exit $RC
