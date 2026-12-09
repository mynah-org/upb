#!/bin/bash
# B30D Amendment-1 launcher (holds no GPU lock while waiting): waits (60 s checks, max 100 min) for the CPU re-gate
# (b30d_a1_regate_rd/results.json); BLOCKED unless it is COMPLETE; then b30d_train.sh on joint_b30d_a1, with the combined dev
# set built on the B30U seed-2 run when it exists (it contains b30u and b30u2), else on B30U seed 1. usage: b30d_a1_launch.sh RUN_DIR
RD=$1; W=/home/gabriele/fable-upb-staging/regression/weekend_dgx2; RG=$W/b30d_a1_regate_rd/results.json; RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime
mkdir -p $RD
for i in $(seq 1 100); do [ -s $RG ] && break; sleep 60; done
ST=$(python3 -c "import json;print(json.load(open('$RG')).get('status'))" 2>/dev/null || echo MISSING)
if [ "$ST" != COMPLETE ]; then
  python3 -c "import json;json.dump({'status':'BLOCKED','taxonomy':'BLOCKED','note':'Amendment-1 re-gate status $ST (b30d_a1_regate_rd)'},open('$RD/results.json','w'),indent=1)"; exit 0
fi
B=WKD2-B30U-train; S2=$(ls -d $RUNS/dgx2*/runs/WKD2-B30U-s2-2* 2>/dev/null | sort | tail -1); [ -n "$S2" ] && [ -s $S2/dev/results.json ] && B=WKD2-B30U-s2
echo "re-gate COMPLETE; combined dev base $B"
WK_JOINT=/home/gabriele/fable-upb-staging/weekend/shared/joint_b30d_a1 WK_BASE_RUN=$B exec bash $W/b30d_train.sh $RD
