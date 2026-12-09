#!/bin/bash
# R1 Beja quantity acquisition, one arm; $1 = run dir, $2 = arm, $3 = steps
source "$(dirname "$0")/common.sh"
B=/home/gabriele/fable-upb-staging/run/beja
$PY $X/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl \
  --arm $2 --steps ${3:-1500} --ckpt-every 500 --log-every 50 --device cuda --out $1/train | tail -30
python3 - <<PYEOF
import json
rows=[json.loads(l) for l in open("$1/train/progress.jsonl")]
tr=[r for r in rows if r.get("kind")=="train"]
json.dump({"status":"COMPLETE","arm":"$2","first":tr[0],"last":tr[-1],"steps":tr[-1]["step"]},open("$1/results.json","w"),indent=1)
PYEOF
