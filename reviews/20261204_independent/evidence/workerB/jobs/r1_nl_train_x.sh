#!/bin/bash
# As r1_nl_train.sh with extra trainer options in EXTRA (e.g. "--w-preserve 5"); $1 run dir, $2 arm, $3 steps; env NL.
source "$(dirname "$0")/common.sh"
B=${NL:?}; RUNDIR=$1
preflight_failed() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUNDIR/results.json','w'))"; exit 0; }
timeout 900 $PY $X/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl \
  --arm $2 --seed ${SEED:-20261201} ${EXTRA:-} --dry-run --device cuda --out $1/preflight > $1/preflight.log 2>&1 || preflight_failed dry_run
echo PREFLIGHT_OK
$PY $X/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl \
  --arm $2 --seed ${SEED:-20261201} ${EXTRA:-} --steps ${3:-1500} --ckpt-every 500 --log-every 50 --device cuda --out $1/train | tail -30
python3 - <<PYEOF
import json
rows=[json.loads(l) for l in open("$1/train/progress.jsonl")]
tr=[r for r in rows if r.get("kind")=="train"]
json.dump({"status":"COMPLETE","arm":"$2","extra":"${EXTRA:-}","first":tr[0],"last":tr[-1],"steps":tr[-1]["step"]},open("$1/results.json","w"),indent=1)
PYEOF
