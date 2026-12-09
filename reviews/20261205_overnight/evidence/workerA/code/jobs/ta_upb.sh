#!/bin/bash
# Track B5: released UPB-23 encoder on the Tamil-adapted backbone; $1 run dir
set -uo pipefail
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python; D=/home/gabriele/fable-upb-staging/regression; RUNDIR=$1
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
timeout 1200 $PY $D/ta_upb.py $1/preflight cuda 1 > $1/preflight.log 2>&1 || { echo PREFLIGHT_FAILED; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED'},open('$RUNDIR/results.json','w'))"; exit 0; }
echo PREFLIGHT_OK
$PY $D/ta_upb.py $1/gen cuda 60 2>&1 | tail -3
cp $1/gen/results.json $1/results.json
