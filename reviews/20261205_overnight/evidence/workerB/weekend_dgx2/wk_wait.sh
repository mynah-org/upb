#!/bin/bash
# Cross-lane dependency wait (CPU, holds no GPU lock): wk_wait.sh RUN_DIR QUEUE_FILE ENTRY_ID MAX_S -- command args...
# Waits (60 s checks) until ENTRY_ID in QUEUE_FILE is terminal (not PENDING / RUNNING), then execs the command. Timeout ->
# results.json {"status": "BLOCKED", "taxonomy": "BLOCKED"} (missing prerequisite), exit 0.
RD=$1; QF=$2; ID=$3; MAX=$4; shift 5; mkdir -p $RD; t=0
st() { python3 -c "import json,sys;print({e['id']:e.get('status') for e in json.load(open('$QF'))}.get('$ID','MISSING'))"; }
while :; do s=$(st); case $s in PENDING|RUNNING|MISSING) ;; *) break;; esac
  [ $t -ge $MAX ] && { python3 -c "import json;json.dump({'status':'BLOCKED','taxonomy':'BLOCKED','note':'prerequisite $ID still $s after $MAX s'},open('$RD/results.json','w'),indent=1)"; exit 0; }
  sleep 60; t=$((t+60)); done
echo "$(date -u +%FT%TZ) prerequisite $ID = $s after $t s"
exec "$@"
