#!/bin/bash
# A40F-single summary (CPU): vib_summary.py unchanged on base, K1, N15 -> out/N15s3, VD -> out/VD3 (seed 20261203, 1500 steps),
# VIB_REF VD=N15. usage: a40f_summary.sh RUNDIR
set +e
S=/home/gabriele/fable-upb-staging; V=$S/regression/voice_inv; W=$S/regression/weekend_dgx1/a40f; RUNDIR=$1; mkdir -p $RUNDIR
ROOT=$W/out_root; OUTP=$W/A40F_single
for f in $ROOT $OUTP.txt $OUTP.json; do [ -e $f ] && { echo "{\"status\":\"PREFLIGHT_FAILED\",\"note\":\"output exists $f\"}" > $RUNDIR/results.json; exit 0; }; done
mkdir -p $ROOT; for m in base:base K1:K1 N15:N15s3 VD:VD3; do ln -s $V/out/${m#*:} $ROOT/${m%%:*}; done
VIB_REF=VD=N15 VIB_EXTRA_REFS=K1,N15 VIB_PATH="table path, A40F seed 20261203" timeout 1800 $S/cpu.sh $V/vib_summary.py $ROOT $S/regression/reuse_h1kv/items_x.json $S/regression/reuse_h1/realcal.json $OUTP > $RUNDIR/summary.log 2>&1
grep -q VIB_SUMMARY_DONE $RUNDIR/summary.log && ST=COMPLETE || ST=INCONCLUSIVE
echo "{\"status\":\"$ST\",\"outputs\":[\"$OUTP.txt\",\"$OUTP.json\"]}" > $RUNDIR/results.json; cat $RUNDIR/results.json
