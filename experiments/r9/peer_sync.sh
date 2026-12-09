#!/usr/bin/env bash
# Pull the peer worker's small readout files (JSON / JSONL only: no audio, no checkpoints) so that cross-machine
# comparisons and conditional continuations run without any third machine. Pull-only, never deletes, never
# overwrites a newer local file. Loops every 10 minutes; one instance per worker (flock).
# usage: peer_sync.sh PEER_IP   -> ~/fable-upb-staging/regression/upb_native_r9/peer/{runs,summaries}
set -uo pipefail
PEER=${1:?peer address}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
mkdir -p "$R9/peer"
exec 9> "$R9/peer/.sync.lock"; flock -n 9 || { echo "already running"; exit 0; }
while true; do
  rsync -a --update --prune-empty-dirs -e "ssh -o BatchMode=yes -o ConnectTimeout=10" \
    --include='*/' --include='*.json' --include='*.jsonl' --include='*.md' --include='*.txt' --include='*.sha256' \
    --exclude='*' --max-size=40m \
    "$PEER:$R9/runs" "$PEER:$R9/summaries" "$R9/peer/" >> "$R9/peer/sync.log" 2>&1
  echo "$(date -u +%FT%TZ) rc=$?" > "$R9/peer/last_sync.txt"
  sleep 600
done
