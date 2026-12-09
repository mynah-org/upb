#!/bin/bash
# Budget gate wrapper: gate.sh LIMIT_H RUNDIR CMD... runs CMD only if the weekend GPU ledger shows used <= LIMIT_H, else writes
# results.json PREFLIGHT_FAILED (stage budget_gate) in RUNDIR. The decision and the value are printed.
L=$1; RD=$2; shift 2
U=$(python3 /home/gabriele/fable-upb-staging/regression/weekend_dgx1/ledger.py | tail -1 | sed -n "s/.*used \([0-9.]*\) GPU-h.*/\1/p")
echo "budget gate: used ${U:-?} h, limit $L h"
if python3 -c "import sys;sys.exit(0 if float(\"${U:-99}\") <= float(\"$L\") else 1)"; then exec "$@"; fi
mkdir -p $RD; python3 -c "import json,sys;json.dump({\"status\":\"PREFLIGHT_FAILED\",\"stage\":\"budget_gate\",\"used_h\":sys.argv[1],\"limit_h\":sys.argv[2]},open(sys.argv[3],\"w\"))" "${U:-?}" "$L" "$RD/results.json"
echo "BLOCKED by budget gate"
