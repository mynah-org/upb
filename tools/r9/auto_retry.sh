#!/usr/bin/env bash
# On-box bounded retry of journalled recovery readouts that were killed by their time limit while giving way to
# higher-priority lanes. Uses qretry.py (at most 2 retries per entry, previous outcome kept in the entry history);
# nothing else is touched. The generation journal survives every kill, so an entry that exhausts its retries can be
# resumed later under a new id. Checks every 15 minutes; one instance per worker. usage: auto_retry.sh QUEUE.json
set -uo pipefail
Q=${1:?queue}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
exec 9> "$R9/.auto_retry.lock"; flock -n 9 || exit 0
while true; do
  ids=$(python3 "$R9/qstat.py" "$Q" | awk '$1=="FAILED" && $2 ~ /^R9-RECOVER-/ && $3=="NO_RESULT" && $4=="-15" {print $2}')
  for id in $ids; do
    python3 "$R9/qretry.py" "$Q" "time limit while yielding to higher-priority lanes; resumes from the journal (auto_retry)" "$id" >> "$R9/auto_retry.log" 2>&1
    echo "$(date -u +%FT%TZ) $id" >> "$R9/auto_retry.log"
  done
  sleep 900
done
