#!/bin/bash
# TAE step 2 (CPU, in the queue slot): head refit on the TAE-dump trajectories with worker A's eos_fit.py (copied
# unchanged as eos_fit_copy.py; D1 tool eos_head_refit.py unchanged), offline replay, then the candidate delta.
# $1 run dir. Status COMPLETE only if the fit produced a head.
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
T=/home/gabriele/fable-upb-staging/regression/ta_eos/refit; RUNDIR=$1; C=/home/gabriele/fable-upb-staging/cpu.sh
DUMP=$(latest TAE-dump)/eos
[ -f $DUMP/index_0.jsonl ] || { python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'no dump'},open('$RUNDIR/results.json','w'))"; exit 0; }
$C $T/eos_fit_copy.py $DUMP $RUNDIR/fit 1e-3 > $RUNDIR/fit.log 2>&1
[ -f $RUNDIR/fit/head_refit.pt ] || { python3 -c "import json;json.dump({'status':'FAILED','stage':'fit'},open('$RUNDIR/results.json','w'))"; tail -20 $RUNDIR/fit.log; exit 0; }
$C $T/make_delta.py $RUNDIR/fit $RUNDIR > $RUNDIR/make_delta.log 2>&1 || { python3 -c "import json;json.dump({'status':'FAILED','stage':'delta'},open('$RUNDIR/results.json','w'))"; exit 0; }
cat $RUNDIR/fit.log | tail -25
python3 -c "import json;json.dump({'status':'COMPLETE','fit':'$RUNDIR/fit','delta':'$RUNDIR/train/delta_004000.safetensors'},open('$RUNDIR/results.json','w'))"
