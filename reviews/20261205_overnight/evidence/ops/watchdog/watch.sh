#!/bin/bash
# Mac-side watchdog: every 10 min probe both workers; EXIT (so the coordinator is notified) on
#  - any PENDING entry blocked by a non-pass terminal dependency, or
#  - a runnable PENDING entry with nothing RUNNING on its lanes (dispatch stall), or
#  - GPU mean < 5 % on two consecutive probes (20 min), whatever the queue says (an empty queue with budget left is also idle).
# Idle acknowledgement: a file ack_idle_<host> holding a UTC epoch suppresses IDLEGPU for that host until then
# (capped at 60 min after the file was written); BLOCKED / STALL are never suppressed. Hosts: $WATCH_HOSTS (default "dgx dgx2").
# Writes the triggering probe to watch_alert.json next to this script. Bounded: max 90 probes (15 h).
D=$(cd "$(dirname "$0")" && pwd); P=$D/queue_probe.py; declare -A idle
for i in $(seq 90); do
  for h in ${WATCH_HOSTS:-dgx dgx2}; do
    j=$(ssh -o ConnectTimeout=20 $h python3 - < $P 2>/dev/null) || { echo "{\"host\":\"$h\",\"error\":\"ssh/probe failed\"}" > $D/watch_alert.json; exit 2; }
    r=$(python3 -c "
import json,sys; o=json.loads(sys.argv[1]); h=sys.argv[2]
busy = bool(o['running'] or o['pending_runnable'])
if o['blocked']: print('BLOCKED'); sys.exit()
if o['pending_runnable'] and not o['running']: print('STALL'); sys.exit()
print('IDLEGPU' if o['gpu_mean'] < 5 else 'OK')  # idle GPU counts even with an empty queue (overnight budget not exhausted)" "$j" $h)
    a=$D/ack_idle_$h; if [ "$r" = IDLEGPU ] && [ -f $a ]; then now=$(date +%s); until=$(cat $a); cap=$(( $(stat -f %m $a) + 3600 ));
      [ $until -gt $cap ] && until=$cap; [ $now -lt $until ] && { r=OK_ACKED; echo "$(date -u +%H:%M) $h idle acknowledged until $(date -u -r $until +%H:%M)"; }; fi
    if [ "$r" = IDLEGPU ]; then idle[$h]=$(( ${idle[$h]:-0} + 1 )); else idle[$h]=0; fi
    if [ "$r" = BLOCKED ] || [ "$r" = STALL ] || [ "${idle[$h]}" -ge 2 ]; then echo "{\"host\":\"$h\",\"reason\":\"$r\",\"probe\":$j}" > $D/watch_alert.json; cat $D/watch_alert.json; exit 1; fi
  done
  echo "$(date -u +%H:%M) ok"; sleep 600
done
