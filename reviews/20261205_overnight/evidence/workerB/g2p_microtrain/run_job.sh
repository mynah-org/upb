#!/bin/bash
# Queue wrapper for the prepared g2pmt-*.job files (PREREG_MICROTRAIN.md). The jobs refuse to start while any other
# GPU process exists (v3_job_head.sh foreign check), so wait up to WAIT_S for the GPU to be free, then run the job.
# usage: run_job.sh RUNDIR JOBNAME
RUNDIR=$1; J=$2; G=$HOME/fable-upb-staging/regression/g2p_microtrain; mkdir -p $RUNDIR
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2]},open('$RUNDIR/results.json','w'),indent=1)" "$1" "$2"; exit 0; }
[ -s $G/arms/PREP_PASS ] || res PREFLIGHT_FAILED "no arms/PREP_PASS"
[ -s $G/jobs/$J.job ] || res PREFLIGHT_FAILED "missing job $J"
WAIT_S=${WAIT_S:-10800}; t=0
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -v '^$')" ]; do
  [ $t -ge $WAIT_S ] && res INCONCLUSIVE "GPU never free within $WAIT_S s"; sleep 60; t=$((t+60)); done
echo "GPU free after $t s; starting $J $(date -Is)"
bash $G/jobs/$J.job > $RUNDIR/job.log 2>&1; rc=$?
{ [ $rc = 0 ] && grep -qE "${J}_DONE( rc=0)?$" $RUNDIR/job.log; } && res COMPLETE "rc 0" || res FAIL "rc $rc (see job.log)"
