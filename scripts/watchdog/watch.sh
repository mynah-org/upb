#!/usr/bin/env bash
# Mac-side watchdog (v2, 2026-12-05, overnight audit F10/F11). Every 10 min probe each host's lanes; EXIT with
# watch_alert.json (so the coordinator is notified) on:
#  BLOCKED   a PENDING entry whose dependency is missing or terminal outside its allow list (dispatcher semantics),
#            or a configured lane whose queue file is missing;
#  STALL     a lane with a runnable entry and nothing RUNNING on that lane;
#  IDLEGPU   GPU max over a 30 s window < 5 % on two consecutive probes (an empty queue with budget left is idle too);
#  TELEMETRY no valid GPU sample on two consecutive probes (an error is never counted as idle);
#  SSH       probe unreachable or hung (connect 20 s, keepalive 4 x 15 s).
# Idle acknowledgement: ack_idle_<host> holding an integer epoch suppresses IDLEGPU only, capped at 60 min after the
# file was written. Hosts: $WATCH_HOSTS (default "dgx dgx2"). Bounded: max 90 probes (15 h).
# Test: bash watch_selftest.sh (fault injection on the decision function and the probe, no ssh).
set -u
[ "${BASH_VERSINFO[0]}" -ge 4 ] || { echo "needs bash >= 4"; exit 3; }
D=$(cd "$(dirname "$0")" && pwd); P=$D/queue_probe.py
lanes_of() { case $1 in dgx) echo dgx1;; dgx2) echo dgx2;; *) echo "";; esac; }   # lane-name prefixes
decide() {  # $1 = probe JSON -> one of BLOCKED STALL IDLE TELEM OK
  python3 -c "
import json,sys; o=json.loads(sys.argv[1])
if o.get('error') or o.get('missing_lanes') or o['blocked']: print('BLOCKED'); sys.exit()
if o['stall']: print('STALL'); sys.exit()
if o['gpu_max'] is None: print('TELEM'); sys.exit()
print('IDLE' if o['gpu_max'] < 5 else 'OK')" "$1"
}
acked() {  # $1 host -> 0 if an idle acknowledgement is valid now
  local a=$D/ack_idle_$1 until cap
  [ -f "$a" ] || return 1
  until=$(tr -dc 0-9 < "$a"); [ -n "$until" ] || return 1
  cap=$(( $(stat -f %m "$a" 2>/dev/null || stat -c %Y "$a") + 3600 )); [ "$until" -gt "$cap" ] && until=$cap
  [ "$(date +%s)" -lt "$until" ]
}
alert() { echo "{\"host\":\"$1\",\"reason\":\"$2\",\"probe\":${3:-null}}" > "$D/watch_alert.json"; cat "$D/watch_alert.json"; exit "${4:-1}"; }
[ "${1:-}" = "--decide" ] && { decide "$2"; exit 0; }   # used by the self-test
declare -A idle telem
for i in $(seq 90); do
  for h in ${WATCH_HOSTS:-dgx dgx2}; do
    j=$(ssh -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "$h" python3 - $(lanes_of "$h") < "$P" 2>/dev/null) || alert "$h" SSH null 2
    r=$(decide "$j")
    [ "$r" = IDLE ] && acked "$h" && { echo "$(date -u +%H:%M) $h idle acknowledged"; r=OK; }
    if [ "$r" = IDLE ]; then idle[$h]=$(( ${idle[$h]:-0} + 1 )); else idle[$h]=0; fi
    if [ "$r" = TELEM ]; then telem[$h]=$(( ${telem[$h]:-0} + 1 )); else telem[$h]=0; fi
    case $r in BLOCKED|STALL) alert "$h" "$r" "$j";; esac
    [ "${idle[$h]}" -ge 2 ] && alert "$h" IDLEGPU "$j"
    [ "${telem[$h]}" -ge 2 ] && alert "$h" TELEMETRY "$j"
  done
  echo "$(date -u +%H:%M) ok"; sleep 600
done
