#!/usr/bin/env bash
# Keeps a worker able to continue the campaign with nobody connected (cron, every 10 minutes; flock: one instance).
# It never stops or modifies a job. It only (1) starts the campaign lane's worker if its tmux session is gone (the
# worker loop of start_worker.sh ends after four 12-hour runs; start_worker.sh does nothing if the session exists),
# (2) copies this machine's queue files into runs/QUEUE-SNAPSHOT/ so that the peer's synchronisation carries them
# (budget guard and morning report read both machines' queues), (3) restarts the page-cache guard and the peer
# synchronisation if they are not running, (4) on request keeps the listening-pack loop alive.
# 2026-12-11: a helper is started from a subshell that closes the lock descriptor ITSELF (exec 7>&-): closing it only on the
# helper's command left the backgrounding shell holding the lock, and every later run exited at the flock (ledger OWN-44).
# usage: night_keeper.sh LANE [LANE ...]      (machine settings from lanes.env)
set -uo pipefail
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
Q=/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues
# shellcheck disable=SC1091
source "$R9/lanes.env"
exec 7> "$R9/.night_keeper.lock"; flock -n 7 || exit 0
SNAP=$R9/runs/QUEUE-SNAPSHOT; mkdir -p "$SNAP"
{
  for lane in "$@"; do
    tmux has-session -t "upb-$lane" 2>/dev/null || { echo "$(date -u +%FT%TZ) lane $lane has no worker session: starting"; bash "$R9/start_worker.sh" "$lane" "$COMMIT" | head -2; }
  done
  date -u +%s > "$SNAP/snapshot_at.txt.tmp" && mv "$SNAP/snapshot_at.txt.tmp" "$SNAP/snapshot_at.txt"      # read by the peer's budget guard
  for f in "$Q"/campaign_20261209_*.json; do cp -p "$f" "$SNAP/$(basename "$f").tmp" && mv "$SNAP/$(basename "$f").tmp" "$SNAP/$(basename "$f")"; done
  pgrep -f "$R9/cache_guard.sh" > /dev/null || { echo "$(date -u +%FT%TZ) cache guard not running: starting"; ( exec 7>&-; cd "$R9" && nohup bash "$R9/cache_guard.sh" < /dev/null > /dev/null 2>&1 & ); }
  pgrep -f "peer_sync.sh $PEER" > /dev/null || { echo "$(date -u +%FT%TZ) peer sync not running: starting"; ( exec 7>&-; cd "$R9" && nohup bash peer_sync.sh "$PEER" < /dev/null > /dev/null 2>&1 & ); }
  if [[ -s "$R9/listening/r10_pack_loop.sh" && -e "$R9/.keep_r10_pack_loop" ]]; then
    pgrep -f "listening/r10_pack_loop.sh" > /dev/null || ( exec 7>&-; cd "$R9" && nohup bash listening/r10_pack_loop.sh < /dev/null > /dev/null 2>&1 & )
  fi
  echo "$(date -u +%FT%TZ) ok lanes=$* gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null | head -1)"
} >> "$SNAP/keeper.log" 2>&1
