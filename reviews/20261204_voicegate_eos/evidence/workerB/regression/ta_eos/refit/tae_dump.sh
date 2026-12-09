#!/bin/bash
# TAE step 1 (GPU): EOS trajectories of the Tamil-ADAPTED backbone (B11 lora4000 merged), head silenced, labels from audio.
# $1 run dir. Copy of worker A jobs/eos_dump.sh logic; script regression/ta_eos/refit/eos_dump_ta.py.
set -uo pipefail
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python; T=/home/gabriele/fable-upb-staging/regression/ta_eos/refit; RUNDIR=$1
DELTA=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/B11-ta3-lora4000-20261204T031320Z/train/delta_004000.safetensors
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
cd /home/gabriele/fable-upb-staging/regression/short_utterance_20261202
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUNDIR/results.json','w'))"; exit 0; }
[ -f $DELTA ] || pf delta
TA_FIRST=1 timeout 900 $PY $T/eos_dump_ta.py $1/preflight cuda 0 60 2 $DELTA > $1/preflight.log 2>&1 || pf generate
grep -q '"ok"' $1/preflight/index_0.jsonl || pf no_rows
echo PREFLIGHT_OK
$PY $T/eos_dump_ta.py $1/eos cuda 0 1 100000 $DELTA 2>&1 | tail -3
python3 - <<PYEOF
import json,collections
R=[json.loads(l) for l in open("$1/eos/index_0.jsonl")]; w=collections.Counter(); k=collections.Counter()
for r in R: w[r.get("why","ok")]+=1; k[(r["kind"],r["split"],r["ok"])]+=1
json.dump({"status":"COMPLETE" if R else "INCOMPLETE","rows":len(R),"labelled":sum(r["ok"] for r in R),"why":dict(w),"cells":{"|".join(map(str,x)):v for x,v in sorted(k.items())}},open("$1/results.json","w"),indent=1)
PYEOF
