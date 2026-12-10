#!/usr/bin/env bash
# Durable campaign lane: one queue worker per machine in tmux, restarted after each runtime limit.
# usage: start_worker.sh LANE COMMIT      (LANE = dgx1r9 | dgx2r9)
set -euo pipefail
LANE=${1:?lane}; COMMIT=${2:?commit}
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
COORD=$REMOTE/coordinator/upb_dual_dgx
QUEUE=$COORD/queues/campaign_20261209_$LANE.json
RUNTIME=$REMOTE/worker-runtime/$LANE
mkdir -p "$RUNTIME/runs"
[[ -s "$QUEUE" ]] || echo "[]" > "$QUEUE"
if tmux has-session -t "upb-$LANE" 2>/dev/null; then echo "session upb-$LANE already exists"; exit 0; fi
# Safeguards v3: one GPU lock file per machine, the same absolute path for every lane (the worker refuses to start
# without it); before every worker start the lane is recovered (a RUNNING entry left by a dead worker is never
# skipped over: qrecover.py exits 3 when a worker lives, 4 when a job lives; then no worker is started this round).
GPULOCK=$REMOTE/worker-runtime/machine_gpu.lock
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
tmux new-session -d -s "upb-$LANE" "cd $COORD && for i in 1 2 3 4; do date; python3 $R9/qrecover.py $QUEUE 'worker start' 2>&1 | tee -a $RUNTIME/keeper.log; rc=\${PIPESTATUS[0]}; if [ \$rc -eq 0 ]; then python3 scripts/queue_worker.py --queue $QUEUE --runtime $RUNTIME --root $REMOTE/upb-remote --coord $COORD --worker $LANE --commit $COMMIT --python /home/gabriele/mynah-s2s/.venv-v2/bin/python --max-runtime-s 28800 --gpu-lock $GPULOCK --job-scope systemd 2>&1 | tee -a $RUNTIME/keeper.log; else echo \"recovery exit \$rc: worker not started this round\" | tee -a $RUNTIME/keeper.log; fi; sleep 20; done"
sleep 3; tmux has-session -t "upb-$LANE" && cat "$RUNTIME/heartbeat.json" 2>/dev/null | head -8
