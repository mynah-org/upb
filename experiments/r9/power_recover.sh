#!/usr/bin/env bash
# After a reboot or power cut: put interrupted entries back in the queues (qrecover.py), restart every campaign
# lane of this machine, the page-cache guard, the peer readout sync and the bounded retry daemon. Idempotent: lanes whose worker is alive
# are left alone. Machine-local settings (lanes, peer address, commit) live in an untracked file beside this script:
#   lanes.env:  LANES="dgx1r9 dgx1r9t ..."  PEER=<address>  COMMIT=<sha>  RETRY_LANE=<lane>
# usage: power_recover.sh [REASON]      (also run by cron @reboot)
set -uo pipefail
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
Q=/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues
# shellcheck disable=SC1091
source "$R9/lanes.env"
REASON=${1:-"machine restarted (power cut) at $(uptime -s)"}
exec 8> "$R9/.power_recover.lock"; flock -n 8 || exit 0
{
  echo "== $(date -u +%FT%TZ) $REASON"
  for lane in $LANES; do
    python3 "$R9/qrecover.py" "$Q/campaign_20261209_$lane.json" "$REASON"
    bash "$R9/start_worker.sh" "$lane" "$COMMIT" | head -3
  done
  pgrep -f "$R9/cache_guard.sh" > /dev/null || ( cd "$R9" && nohup bash "$R9/cache_guard.sh" < /dev/null > /dev/null 2>&1 8>&- & )
  ( cd "$R9" && nohup bash peer_sync.sh "$PEER" < /dev/null > /dev/null 2>&1 8>&- & )
  ( cd "$R9" && nohup bash auto_retry.sh "$Q/campaign_20261209_$RETRY_LANE.json" < /dev/null > /dev/null 2>&1 8>&- & )
} >> "$R9/power_recover.log" 2>&1
