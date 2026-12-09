#!/bin/bash
# Track B5b readout: realigned encoders (queue ids in $2..) against the released encoder and the table, on the adapted
# and on the unmodified backbone; $1 run dir, then NAME=QUEUE_ID ...
source "$(dirname "$0")/common.sh"; set +e
RUNDIR=$1; shift; ENC=""
for spec in "$@"; do n=${spec%%=*}; d=$(latest ${spec#*=}); [ -f "$d/cpe_checkpoint.safetensors" ] && ENC="$ENC $n=$d" || echo "SKIPPED $n"; done
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
ENCODERS="$ENC" timeout 1200 $PY /home/gabriele/fable-upb-staging/regression/ta_upb.py $RUNDIR/preflight cuda 1 > $RUNDIR/preflight.log 2>&1 || { echo PREFLIGHT_FAILED; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED'},open('$RUNDIR/results.json','w'))"; exit 0; }
ENCODERS="$ENC" $PY /home/gabriele/fable-upb-staging/regression/ta_upb.py $RUNDIR/gen cuda 60 2>&1 | tail -3
cp $RUNDIR/gen/results.json $RUNDIR/results.json
