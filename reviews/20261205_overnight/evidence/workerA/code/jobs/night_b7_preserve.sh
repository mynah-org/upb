#!/bin/bash
# B7 preservation readout (CPU, seconds): paired PER vs the released pairing, pooled / calibrated / per language. $1 run dir.
source "$(dirname "$0")/common.sh"; set +e
S=/home/gabriele/fable-upb-staging; N=$S/regression/night; RUNDIR=$1; mkdir -p $N
P=$(latest B7-access-preserve23); RES=$P/gen/results.json; echo "B7 preserve run: $P"
if [ ! -s "$RES" ]; then python3 -c "import json;json.dump({'status':'INCONCLUSIVE','note':'no results.json in $P/gen'},open('$RUNDIR/results.json','w'))"; exit 0; fi
CUDA_VISIBLE_DEVICES="" timeout 900 $PY $S/regression/preserve_an.py $RES $N/B7_preserve > $RUNDIR/preserve_an.log 2>&1; rc=$?; tail -3 $RUNDIR/preserve_an.log
python3 -c "import json;json.dump({'status':'COMPLETE' if $rc==0 else 'INCONCLUSIVE','rc':$rc,'results':'$RES','outputs':['$N/B7_preserve.txt','$N/B7_preserve.json']},open('$RUNDIR/results.json','w'),indent=1)"
