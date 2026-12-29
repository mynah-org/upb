#!/usr/bin/env bash
# After a reboot or power cut: put interrupted entries back in the queues (qrecover.py), restart every campaign
# lane of this machine, the page-cache guard, the peer readout sync and the bounded retry daemon. Idempotent: lanes whose worker is alive
# are left alone. Machine-local settings (lanes, peer address, commit) live in an untracked file beside this script:
#   lanes.env:  LANES="dgx1r9 dgx1r9t ..."  PEER=<address>  COMMIT=<sha>  RETRY_LANE=<lane>
# usage: power_recover.sh [REASON]      (also run by cron @reboot)
set -uo pipefail
R9=${UPB_R9:-/home/gabriele/fable-upb-staging/regression/upb_native_r9}
Q=${UPB_QDIR:-/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues}
START=${UPB_START_WORKER:-$R9/start_worker.sh}; SIDE=${UPB_SIDE_SERVICES:-1}     # overridable for the isolated tests only
# shellcheck disable=SC1091
source "$R9/lanes.env"
REASON=${1:-"machine restarted (power cut) at $(uptime -s)"}
exec 8> "$R9/.power_recover.lock"; flock -n 8 || exit 0
{
  echo "== $(date -u +%FT%TZ) $REASON"
  for lane in $LANES; do
    python3 "$R9/qrecover.py" "$Q/campaign_20261209_$lane.json" "$REASON"; rc=$?
    # 0 recovered (or nothing to recover); 3 a worker is alive on this queue (nothing to do, start_worker.sh is a no-op
    # for a living session). Anything else (4: a job is alive without its worker; a crash of the recovery itself):
    # the lane is NOT started: a worker on an unrecovered queue could run next to, or instead of, the interrupted job.
    if [[ $rc -eq 0 || $rc -eq 3 ]]; then bash "$START" "$lane" "$COMMIT" | head -3
    else echo "ALERT lane $lane: qrecover.py exit $rc, worker NOT started (needs a look: qlive.py, the queue file)"; fi
  done
  [[ "$SIDE" == 1 ]] || exit 0
  pgrep -f "$R9/cache_guard.sh" > /dev/null || ( cd "$R9" && nohup bash "$R9/cache_guard.sh" < /dev/null > /dev/null 2>&1 8>&- & )
  ( cd "$R9" && nohup bash peer_sync.sh "$PEER" < /dev/null > /dev/null 2>&1 8>&- & )
  ( cd "$R9" && nohup bash auto_retry.sh "$Q/campaign_20261209_$RETRY_LANE.json" < /dev/null > /dev/null 2>&1 8>&- & )
} >> "$R9/power_recover.log" 2>&1
