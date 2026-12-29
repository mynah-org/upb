#!/usr/bin/env bash
# Copy ONE checkpoint of the peer worker that lives OUTSIDE the campaign's run tree (a parent trained under the
# gap-cycle staging), box to box, verified against the index file the trainer wrote beside it. Never overwrites; the
# peer's files are only read. No waiting: a checkpoint that is not there yet is a FAILED fetch (queue it after the run).
# usage: fetch_peer_path.sh PEER_TRAIN_DIR STEP NAME   -> $R9/runs/FROM-PEER/NAME/checkpoint_NNNNNN.{pt,json}, fetch.json
set -euo pipefail
SRC=${1:?}; STEP=${2:?}; NAME=${3:?}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ && "$STEP" =~ ^[0-9]+$ && "$SRC" == /home/gabriele/fable-upb-staging/* && "$SRC" != *..* ]] || { echo "bad arguments" >&2; exit 2; }
# shellcheck disable=SC1091
source "$R9/lanes.env"
N=$(printf 'checkpoint_%06d' "$STEP"); DST=$R9/runs/FROM-PEER/$NAME
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20)
mkdir -p "$DST"
test ! -e "$DST/$N.pt"
rsync -a -e "${SSH[*]}" "${PEER}:${SRC}/$N.json" "$DST/$N.json.part"
SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['full_sha256'])" "$DST/$N.json.part")
[[ "$SHA" =~ ^[0-9a-f]{64}$ ]]
nice -n 15 rsync -a -e "${SSH[*]}" "${PEER}:${SRC}/$N.pt" "$DST/$N.pt.part"
echo "$SHA  $DST/$N.pt.part" | sha256sum -c --quiet
mv "$DST/$N.pt.part" "$DST/$N.pt"; mv "$DST/$N.json.part" "$DST/$N.json"
rsync -a -e "${SSH[*]}" "${PEER}:${SRC}/config.json" "$DST/config.json" || true
printf '{"status": "COMPLETE", "name": "%s", "source": "%s", "step": %s, "sha256": "%s"}\n' "$NAME" "$SRC" "$STEP" "$SHA" > "$DST/fetch.json"
cat "$DST/fetch.json"
