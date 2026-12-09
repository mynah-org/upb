#!/bin/bash
# Preservation gate + detached CPU probe scoring. $1 run dir, $2 evaluation queue id, $3 kind (ta|kab|none), rest = models (first decides).
source "$(dirname "$0")/common.sh"
S=/home/gabriele/fable-upb-staging; E=$(latest $2)/gen; RD=$1; KIND=$3; shift 3
[ -f "$E/per.json" ] || { python3 -c "import json;json.dump({'status':'INCONCLUSIVE','reason':'no per.json in $E'},open('$RD/results.json','w'))"; exit 0; }
python3 $S/regression/preserve_gate.py $E $RD/results.json "$@" | tee $RD/gate.txt
mkdir -p $S/regression/night; cp $RD/results.json $S/regression/night/gate_$(basename $(dirname $E)).json
T=$S/regression/night/probes_$(basename $(dirname $E))
if [ "$KIND" = ta ]; then setsid nohup $S/cpu.sh $S/regression/ssl_probe_score.py $E/results.json $S/regression/ta_acq/ssl_probe_v2 $S/run/ta2/ta_train_used.jsonl $T.json > $T.log 2>&1 < /dev/null &
elif [ "$KIND" = kab ]; then setsid nohup $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $E/results.json $T.json > $T.log 2>&1 < /dev/null & fi
exit 0
