#!/usr/bin/env bash
# Copy ONE checkpoint of the peer worker box to box (no third machine) and verify its sha256 against the peer's
# training index (arrived through peer_sync). Never overwrites a verified copy; the peer's file is only read.
# usage: fetch_peer_ckpt.sh RUN STEP [WAIT_S]   -> runs/FROM-PEER/RUN/checkpoint_NNNNNN.{pt,json}, runs/FROM-PEER/RUN/fetch.json
set -euo pipefail
RUN=${1:?}; STEP=${2:?}; WAIT=${3:-0}     # WAIT seconds for the peer's index to arrive through peer_sync (CPU sleep, no GPU)
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
# shellcheck disable=SC1091
source "$R9/lanes.env"
N=$(printf 'checkpoint_%06d' "$STEP"); IDX=$R9/peer/runs/$RUN/train/$N.json; DST=$R9/runs/FROM-PEER/$RUN
t0=$(date +%s)
until [[ -s "$IDX" && -s "$R9/peer/runs/$RUN/train/config.json" ]]; do
  (( $(date +%s) - t0 >= WAIT )) && { echo "the peer's index of $RUN step $STEP is not here" >&2; exit 7; }
  sleep 120
done
SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['full_sha256'])" "$IDX")
mkdir -p "$DST"
if [[ ! -s "$DST/$N.pt" ]] || ! echo "$SHA  $DST/$N.pt" | sha256sum -c --quiet 2>/dev/null; then
  test ! -e "$DST/$N.pt"
  nice -n 15 rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "${PEER}:${R9}/runs/$RUN/train/$N.pt" "$DST/$N.pt.part"
  echo "$SHA  $DST/$N.pt.part" | sha256sum -c --quiet
  mv "$DST/$N.pt.part" "$DST/$N.pt"
fi
cp -p "$IDX" "$DST/$N.json"
cp -p "$R9/peer/runs/$RUN/train/config.json" "$DST/config.json"
printf '{"status": "COMPLETE", "run": "%s", "step": %s, "sha256": "%s"}\n' "$RUN" "$STEP" "$SHA" > "$DST/fetch.json"
cat "$DST/fetch.json"
