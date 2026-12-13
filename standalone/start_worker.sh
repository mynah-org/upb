#!/usr/bin/env bash
# One queue worker for standalone entries, in tmux, started from this checkout (standalone/queue_worker.py: the
# worker the campaign lanes run, byte for byte). usage: start_worker.sh [QUEUE_NAME=standalone]
set -euo pipefail
. "$(dirname "$0")/env.sh"
NAME=${1:-standalone}; Q="$UPB_RUNTIME/queues/$NAME.json"; RT="$UPB_RUNTIME/worker/$NAME"
mkdir -p "$UPB_RUNTIME/queues" "$RT/runs"; [[ -s "$Q" ]] || echo "[]" > "$Q"
if tmux has-session -t "=upb-$NAME" 2>/dev/null; then echo "session upb-$NAME exists"; exit 0; fi
# The pane loads env.sh itself: a tmux server that already runs (or one started from cron) does not give the pane this
# shell's exports (HF_HOME, UPB_CPE_ROOT, PYTHONDONTWRITEBYTECODE, ...), and its default shell may not be bash.
tmux new-session -d -s "upb-$NAME" "exec /bin/bash -c '. $UPB_REPO/standalone/env.sh && cd $UPB_REPO && $UPB_PY standalone/queue_worker.py --queue $Q --runtime $RT --root $UPB_REPO --coord $UPB_REPO --worker $NAME --commit $(upb_commit) --python $UPB_PY --max-runtime-s 28800 2>&1 | tee -a $RT/keeper.log'"
tmux set-option -w -t "=upb-$NAME" remain-on-exit off > /dev/null 2>&1 || true      # the session must end with the worker (the keeper reads a session without a worker as "starting or stopping")
sleep 2; tmux has-session -t "=upb-$NAME" && echo "worker upb-$NAME started on $Q"
