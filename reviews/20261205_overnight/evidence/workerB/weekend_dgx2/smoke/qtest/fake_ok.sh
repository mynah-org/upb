#!/bin/bash
RD=$1; set +e
res() { python3 -c "import json,sys;json.dump({\"status\":sys.argv[1],\"note\":sys.argv[2]},open(sys.argv[3],\"w\"))" "$1" "$2" "$RD/results.json"; echo "$1: $2"; exit 0; }
t0=$(date +%s); book() { echo booked; }; sleep 30 & MG_PID=$!
trap 'book; [ -n "${MG_PID:-}" ] && kill $MG_PID 2>/dev/null; false' EXIT
[ "$2" = inc ] && res INCONCLUSIVE "fake"
[ "$2" = pf ] && res PREFLIGHT_FAILED "fake"
python3 -c "import json;json.dump({\"status\":\"COMPLETE\"},open(\"$RD/results.json\",\"w\"))"; echo JOB_DONE
