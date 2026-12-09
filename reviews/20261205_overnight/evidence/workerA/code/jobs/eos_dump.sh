#!/bin/bash
# Track A1 step 1: EOS-head trajectories of Mixed23 and UPB-23 (EOS silenced), labels from audio; $1 run dir
set -uo pipefail
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python; D=/home/gabriele/fable-upb-staging/regression/short_utterance_20261202; RUNDIR=$1
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
cd $D
timeout 900 $PY eos_dump.py $1/preflight cuda 0 60 2 > $1/preflight.log 2>&1 || { echo PREFLIGHT_FAILED; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED'},open('$RUNDIR/results.json','w'))"; exit 0; }
echo PREFLIGHT_OK
$PY eos_dump.py $1/eos cuda 0 1 2>&1 | tail -5
python3 - <<PYEOF
import json,collections
R=[json.loads(l) for l in open("$1/eos/index_0.jsonl")]; c=collections.Counter(); w=collections.Counter()
for r in R: c[(r["regime"],r["system"],r["split"],r["ok"])]+=1; w[r.get("why","ok")]+=1
json.dump({"status":"COMPLETE","rows":len(R),"labelled":sum(r["ok"] for r in R),"why":dict(w),"cells":{"|".join(map(str,k)):v for k,v in sorted(c.items())}},open("$1/results.json","w"),indent=1)
PYEOF
