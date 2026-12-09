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
tmux new-session -d -s "upb-$LANE" "cd $COORD && for i in 1 2 3 4; do date; python3 scripts/queue_worker.py --queue $QUEUE --runtime $RUNTIME --root $REMOTE/upb-remote --coord $COORD --worker $LANE --commit $COMMIT --python /home/gabriele/mynah-s2s/.venv-v2/bin/python --max-runtime-s 28800 2>&1 | tee -a $RUNTIME/keeper.log; sleep 20; done"
sleep 3; tmux has-session -t "upb-$LANE" && cat "$RUNTIME/heartbeat.json" 2>/dev/null | head -8
