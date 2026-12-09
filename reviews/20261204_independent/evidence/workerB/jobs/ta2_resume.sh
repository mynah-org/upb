#!/bin/bash
# Continue an acquisition arm from an earlier run's last state; $1 run dir, $2 arm, $3 total steps, $4 queue id to resume
# from; env NL = plan / manifest dir. The earlier run directory is only read.
source "$(dirname "$0")/common.sh"
B=${NL:-/home/gabriele/fable-upb-staging/run/ta2}; SRC=$(latest $4)/train
[ -f "$SRC/factors_last.safetensors" ] || { echo "NOTHING TO RESUME in $SRC"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'resume_source'},open('$1/results.json','w'))"; exit 0; }
$PY $X/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl \
  --arm $2 --steps $3 --ckpt-every ${CKPT:-2000} --log-every 100 --resume $SRC --device cuda --out $1/train | tail -20
python3 - <<PYEOF
import json
rows=[json.loads(l) for l in open("$1/train/progress.jsonl")]; tr=[r for r in rows if r.get("kind")=="train"]
json.dump({"status":"COMPLETE","arm":"$2","resumed_from":"$SRC","first":tr[0],"last":tr[-1],"steps":tr[-1]["step"]},open("$1/results.json","w"),indent=1)
PYEOF
