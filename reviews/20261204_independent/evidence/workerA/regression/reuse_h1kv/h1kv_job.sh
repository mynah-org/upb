#!/bin/bash
# H1KV (worker A main lane): generation (GPU, no training) of the Kabyle-voice control cells for the H1 2x2, then
# scoring (CPU, synchronous) and the pre-registered readout. $1 = run dir. Outputs: regression/night/H1KV_*.
set +e
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs   # pinned: main lane
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
S=/home/gabriele/fable-upb-staging; H=$S/regression/reuse_h1; K=$S/regression/reuse_h1kv; N=$S/regression/night; RUNDIR=$1
T0=$(date +%s); export JOB_T0=$T0 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false GEN_BUDGET_S=3000; mkdir -p $RUNDIR
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2]},open('$RUNDIR/results.json','w'),indent=1)" "$1" "$2"; exit 0; }
for f in $N/H1_scores.json $H/items.json $H/realcal.json $K/h1kv_gen.py $K/h1kv_summary.py; do [ -s $f ] || res PREFLIGHT_FAILED "missing $f"; done
[ -e $N/H1KV_scores.json ] && res PREFLIGHT_FAILED "output_exists $N/H1KV_scores.json"
$PY $K/h1kv_gen.py $H/items.json $RUNDIR/gen cuda > $RUNDIR/gen.log 2>&1 || res INCONCLUSIVE "generation rc $?"
grep -q '^DONE' $RUNDIR/gen.log || res INCONCLUSIVE "generation incomplete"
T1=$(date +%s)
timeout 7200 $S/cpu.sh $H/h1_score.py $H/items.json $RUNDIR/gen/results.json $N/H1KV_scores.json > $RUNDIR/score.log 2>&1
grep -q H1_SCORE_DONE $RUNDIR/score.log || res INCONCLUSIVE "scoring incomplete"
timeout 900 $S/cpu.sh $K/h1kv_summary.py $H/items.json $H/realcal.json $N/H1_scores.json $N/H1KV_scores.json $N/H1KV > $RUNDIR/summary.log 2>&1
grep -q H1KV_SUMMARY_DONE $RUNDIR/summary.log || res INCONCLUSIVE "summary failed"
T2=$(date +%s)
python3 -c "
import json
o = json.load(open('$N/H1KV.json'))
json.dump({'status': 'COMPLETE', 'readings': o['readings'], 'n_pairs': o['n_pairs'], 'gen_wall_s': $T1 - $T0, 'job_wall_s': $T2 - $T0,
           'outputs': ['$N/H1KV.txt', '$N/H1KV.json']}, open('$RUNDIR/results.json', 'w'), indent=1, ensure_ascii=False)"
echo JOB_DONE
