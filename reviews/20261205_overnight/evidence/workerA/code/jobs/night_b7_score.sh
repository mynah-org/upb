#!/bin/bash
# Tamil probe scores for the B7 encoders (same call as B5b). The CPU scoring (~20-30 min) is launched DETACHED so the queue is
# not held; outputs regression/night/B7_L12.{json,log}. $1 run dir.
source "$(dirname "$0")/common.sh"; set +e
S=/home/gabriele/fable-upb-staging; N=$S/regression/night; RUNDIR=$1; mkdir -p $N
EV=$(latest B7-access-eval); RES=$EV/gen/results.json; echo "B7 eval run: $EV"
if [ ! -s "$RES" ]; then python3 -c "import json;json.dump({'status':'INCONCLUSIVE','note':'no results.json in $EV/gen'},open('$RUNDIR/results.json','w'))"; exit 0; fi
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 setsid nohup $PY $S/regression/ssl_probe_score.py $RES $S/regression/ta_acq/ssl_probe_v2 $S/run/ta2/ta_train_used.jsonl $N/B7_L12.json > $N/B7_L12.log 2>&1 < /dev/null &
PID=$!; echo "detached pid $PID"
python3 -c "import json;json.dump({'status':'COMPLETE','detached_pid':$PID,'results':'$RES','outputs':['$N/B7_L12.json','$N/B7_L12.log'],'note':'scoring continues detached; DONE at the end of the log'},open('$RUNDIR/results.json','w'),indent=1)"
