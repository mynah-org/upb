#!/bin/bash
# KR summary (CPU only, no GPU work): waits (in-job, 60 s checks, at most WAIT_MIN = 150 min) for the detached KR4 probe chain to
# write regression/night/KR4_kab_realign.json, then writes regression/night/KR_summary.{txt,json}. $1 run dir.
set +e
S=/home/gabriele/fable-upb-staging; N=$S/regression/night; RUNDIR=$1; T0=$(date +%s); mkdir -p $RUNDIR
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs
[ -n "${SMOKE:-}" ] && { N=$RUNDIR/night; mkdir -p $N; }
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; exit 0; }
[ -z "${SMOKE:-}" ] && { [ -e $N/KR_summary.txt ] && pf output_exists; }
timeout 60 $S/cpu.sh -c "import json,glob" || pf interpreter
W=0
if [ -z "${SMOKE:-}" ]; then
  for i in $(seq 1 ${WAIT_MIN:-150}); do [ -s $N/KR4_kab_realign.json ] && break; grep -q KR4_CHAIN_DONE $N/KR4_probes.log 2>/dev/null && break
    [ -e $N/KR4_probes.log ] || [ $i -lt 5 ] || break; sleep 60; W=$i; done
fi
SUMMARY_NIGHT=$N timeout 600 $S/cpu.sh $S/regression/kab_realign/kr_summary.py $RUNS $N/KR_summary > $RUNDIR/summary.log 2>&1; RC=$?; cat $RUNDIR/summary.log | head -12
T1=$(date +%s)
python3 -c "import json;json.dump({'status':'COMPLETE' if $RC==0 else 'INCONCLUSIVE','rc':$RC,'waited_min':$W,'job_start':$T0,'job_end':$T1,'gpu_wall_s':0,'outputs':['$N/KR_summary.txt','$N/KR_summary.json']},open('$RUNDIR/results.json','w'),indent=1)"
