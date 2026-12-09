#!/bin/bash
# Background waiter (one process, 10-min checks): exits when a weekend queue entry reaches a terminal status other than PASS,
# when the entry named $1 reaches any terminal status, or when file $2 appears. Prints the reason.
while true; do
  R=$(python3 - "$1" <<'PY'
import json, sys
q = json.load(open("/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/persistent_dgx1.json"))
IGN = set(__import__("os").environ.get("IGNORE", "").split(","))
MINE = {"A10-train-a","A10-train-b","A10-train-c","A10-eval","A20-train-held","A20-train-ceiling","A20-enc-ho","A20-enc-sh","A20-enc-ceil","A20-eval","A31F-train-b","A31F-eval","A40F-train-n","A40F-train-d","A40F-eval","A40F-eval-n","A40F-eval-d","A40F-summary","A10F-train-a","A10F-train-b","A10F-train-c","A10F-eval","A31-train-i","A31-train-p","A31-eval","A31R-train-i","A31R-train-p","A31R-eval","KR5R-preserve-replayonly","B20A-enc-ta","B20A-enc-ctl","B20A-eval","A31N-train-b","A31N-eval","B20A-enc-ctl-r","B20A-eval-r"}
T = {"PASS", "FAIL", "INCONCLUSIVE", "FAILED", "SKIPPED"}
for e in q:
    i, s = e["id"], e.get("status")
    if i in MINE and i not in IGN:
        if s in T - {"PASS"}:
            print(i, s); break
        if i == sys.argv[1] and s in T:
            print(i, s); break
PY
)
  [ -n "$R" ] && { echo "EVENT $R $(date -u +%H:%M)"; exit 0; }
  [ -n "$2" ] && [ -e "$2" ] && { echo "EVENT file $2 $(date -u +%H:%M)"; exit 0; }
  sleep 600
done
