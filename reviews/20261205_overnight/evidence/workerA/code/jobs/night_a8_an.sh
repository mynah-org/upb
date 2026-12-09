#!/bin/bash
# Night analysis of A8 (CPU, a few seconds): eos_confirm_an.py tables + paired differences for the A8 conditions. $1 run dir.
source "$(dirname "$0")/common.sh"; set +e
S=/home/gabriele/fable-upb-staging; N=$S/regression/night; RUNDIR=$1; mkdir -p $N
A8=$(latest A8-twobranch-guidance-refit-confirm); echo "A8 run: $A8"
CUDA_VISIBLE_DEVICES="" timeout 1200 $PY $S/regression/short_utterance_20261202/a8_an.py $A8 $N > $RUNDIR/a8_an.log 2>&1; rc=$?; tail -3 $RUNDIR/a8_an.log
python3 -c "import json;json.dump({'status':'COMPLETE' if $rc==0 else 'INCONCLUSIVE','rc':$rc,'a8_run':'$A8','outputs':['$N/a8_confirm_short.txt','$N/a8_confirm_sent23.txt','$N/a8_confirm_summary.json']},open('$RUNDIR/results.json','w'),indent=1)"
