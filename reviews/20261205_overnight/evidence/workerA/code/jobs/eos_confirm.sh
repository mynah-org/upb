#!/bin/bash
# Track A1 step 3: free-running confirmation of the refitted EOS head (in memory only); $1 run dir, $2 head file
set -uo pipefail
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python; D=/home/gabriele/fable-upb-staging/regression/short_utterance_20261202; RUNDIR=$1
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
cd $D
timeout 900 $PY eos_confirm.py $1/preflight cuda $2 0 60 1 > $1/preflight.log 2>&1 || { echo PREFLIGHT_FAILED; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED'},open('$RUNDIR/results.json','w'))"; exit 0; }
echo PREFLIGHT_OK
$PY eos_confirm.py $1/confirm cuda $2 0 1 2>&1 | tail -3
python3 - <<PYEOF
import json,collections
R=[json.loads(l) for l in open("$1/confirm/index_0.jsonl")]; c=collections.Counter((r["cond"],r["system"]) for r in R)
json.dump({"status":"COMPLETE","rows":len(R),"cells":{"|".join(k):v for k,v in sorted(c.items())}},open("$1/results.json","w"),indent=1)
PYEOF
