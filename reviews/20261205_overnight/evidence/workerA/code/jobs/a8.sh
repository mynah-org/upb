#!/bin/bash
# Track A8: two-branch guidance (voice baseline + text strength) as a release-candidate setting. Steps: EOS-head
# trajectories under that rule; refit on the union with the earlier trajectories; free-running confirmation on the
# held-out short items (two seeds) and on new normal sentences in 23 languages. $1 run dir. Heads stay in memory / in
# research directories; no released file is changed.
set -uo pipefail
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python; S=/home/gabriele/fable-upb-staging; D=$S/regression/short_utterance_20261202; R=$1
OLD=$(ls -d /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/A1-eos-dump-mixed23-upb23-2* | tail -1)/eos
H1=$S/regression/eos_refit_mixed23/fit_l2_1e-3/head_refit.pt; F2=$S/regression/eos_refit_mixed23/fit_union_tv
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
cd $D
timeout 900 $PY eos_dump_tv.py $R/preflight cuda 0 100 1 > $R/preflight.log 2>&1 || { echo PREFLIGHT_FAILED; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED'},open('$R/results.json','w'))"; exit 0; }
$PY eos_dump_tv.py $R/eos_tv cuda 0 1 2>&1 | tail -2
mkdir -p $R/union/dump; for t in $OLD/dump/* $R/eos_tv/dump/*; do ln -sfn $t $R/union/dump/$(basename $t); done
cp $OLD/index_0.jsonl $R/union/index_0.jsonl; cp $R/eos_tv/index_0.jsonl $R/union/index_1.jsonl
CUDA_VISIBLE_DEVICES="" $PY eos_fit.py $R/union $F2 2>&1 | tail -30 > $R/fit.log; tail -3 $R/fit.log
[ -f $F2/head_refit.pt ] || { python3 -c "import json;json.dump({'status':'FIT_FAILED'},open('$R/results.json','w'))"; exit 0; }
HEAD2=$F2/head_refit.pt $PY eos_confirm_tv.py $R/confirm_short cuda $H1 0 1 2>&1 | tail -2
HEAD2=$F2/head_refit.pt MLS_N=10 SEEDS=11 $PY eos_confirm_tv.py $R/confirm_sent23 cuda $H1 0 1 2>&1 | tail -2
python3 - <<PYEOF
import json
n=lambda p: sum(1 for _ in open(p))
json.dump({"status":"COMPLETE","dump_rows":n("$R/eos_tv/index_0.jsonl"),"confirm_short_rows":n("$R/confirm_short/index_0.jsonl"),"confirm_sent23_rows":n("$R/confirm_sent23/index_0.jsonl"),"head2":"$F2/head_refit.pt"},open("$R/results.json","w"),indent=1)
PYEOF
