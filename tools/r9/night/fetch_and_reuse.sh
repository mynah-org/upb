#!/usr/bin/env bash
# Evaluation-only job for the peer worker's checkpoint: wait (no GPU) until the peer's training index of RUN/STEP
# has arrived through peer_sync, copy the checkpoint box to box, verify its sha256 against the index, then run the
# standard cross-voice reuse panel (acq/reuse/run_reuse.sh). Nothing is copied to any third machine.
# usage: fetch_and_reuse.sh RUN STEP LABEL raw|ema [WAIT_S]   -> runs/FROM-PEER/RUN/, runs/REUSE/LABEL/
set -euo pipefail
RUN=${1:?}; STEP=${2:?}; LABEL=${3:?}; W=${4:?}; WAIT=${5:-21600}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
# shellcheck disable=SC1091
source "$R9/lanes.env"
N=$(printf 'checkpoint_%06d' "$STEP"); IDX=$R9/peer/runs/$RUN/train/$N.json; DST=$R9/runs/FROM-PEER/$RUN
t0=$(date +%s)
until [[ -s "$IDX" ]]; do
  (( $(date +%s) - t0 > WAIT )) && { echo "timeout: $IDX did not arrive" >&2; exit 7; }
  sleep 120
done
SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['full_sha256'])" "$IDX")
mkdir -p "$DST"
if [[ ! -s "$DST/$N.pt" ]] || ! echo "$SHA  $DST/$N.pt" | sha256sum -c --quiet 2>/dev/null; then
  rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "${PEER}:${R9}/runs/$RUN/train/$N.pt" "$DST/$N.pt.part"
  echo "$SHA  $DST/$N.pt.part" | sha256sum -c --quiet
  mv "$DST/$N.pt.part" "$DST/$N.pt"
fi
cp -p "$IDX" "$DST/$N.json"
exec bash "$R9/acq/reuse/run_reuse.sh" "$R9/runs/REUSE/$LABEL" "$DST/$N.pt" "$LABEL" "$W"
