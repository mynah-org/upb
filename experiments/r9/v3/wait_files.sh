#!/usr/bin/env bash
# Block until every listed file exists and is non-empty (results pulled from the peer worker by peer_sync.sh), or
# fail after TIMEOUT seconds. Uses no GPU. usage: wait_files.sh TIMEOUT_S FILE [FILE...]
set -uo pipefail
T=${1:?}; shift; t0=$(date +%s)
while true; do
  missing=0; for f in "$@"; do [[ -s "$f" ]] || missing=$((missing + 1)); done
  (( missing == 0 )) && exit 0
  (( $(date +%s) - t0 > T )) && { echo "timeout: $missing file(s) still missing" >&2; exit 7; }
  sleep 300
done
