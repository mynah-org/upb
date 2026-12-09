#!/bin/bash
# K2 = K1 (kab1b, lora, 4000 steps, seed 20261201, corrected replay) with the h-balanced plan run/kab1c.
# In-job preflights (CPU) before the unchanged jobs/r1_nl_train.sh (which adds its own GPU dry-run preflight):
#   1. run/kab1c plan / manifests unchanged since the CPU dry run (sha256 in regression/kab_twin/kab1c_FROZEN_sha256.txt)
#   2. plan status PASS
#   3. STIT preflight rc 0 (PASS / WARNING)
# Any failure -> results.json {"status": "PREFLIGHT_FAILED"} and exit 0 (the queue entry lists it in fail_statuses).
# $1 run dir
set -u
S=/home/gabriele/fable-upb-staging; RD=$1; NLDIR=$S/run/kab1c
pf() { python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RD/results.json"; echo "PREFLIGHT_FAILED: $1"; exit 0; }
(cd $S && sha256sum -c --quiet regression/kab_twin/kab1c_FROZEN_sha256.txt) > $RD/sha_check.log 2>&1 || pf plan_changed
python3 -c "import json,sys;sys.exit(0 if json.load(open('$NLDIR/plan.json'))['status']=='PASS' else 1)" || pf plan_status
STIT_WORKERS=4 timeout 1800 bash $S/jobs/stit_preflight.sh $NLDIR $RD/stit_preflight > $RD/stit_preflight.log 2>&1 || pf stit_preflight
echo "CPU_PREFLIGHT_OK"
UPB_TRIM_SILENCE=0.10,0.15 NL=$NLDIR exec bash $S/jobs/r1_nl_train.sh "$RD" lora 4000
