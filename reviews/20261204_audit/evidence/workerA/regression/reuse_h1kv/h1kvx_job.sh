#!/bin/bash
# H1KV-x (worker A main lane; roadmap U1): Kabyle-voice cells for the 58 new calibrated pairs (5 systems; GPU, no training),
# scoring (CPU), then the unchanged H1KV readout on all pairs. $1 = run dir. Outputs regression/night/H1KVX*.
set +e
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
S=/home/gabriele/fable-upb-staging; H=$S/regression/reuse_h1; K=$S/regression/reuse_h1kv; N=$S/regression/night; RUNDIR=$1
T0=$(date +%s); export JOB_T0=$T0 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false GEN_BUDGET_S=4000; mkdir -p $RUNDIR
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2]},open('$RUNDIR/results.json','w'),indent=1)" "$1" "$2"; exit 0; }
for f in $N/H1_scores.json $N/H1KV_scores.json $K/items_x.json $H/realcal.json $K/h1kvx_gen.py $K/h1kv_summary.py; do [ -s $f ] || res PREFLIGHT_FAILED "missing $f"; done
[ -e $N/H1KVX_scores.json ] && res PREFLIGHT_FAILED "output_exists $N/H1KVX_scores.json"
sha256sum $K/h1kv_summary.py $K/PREREG_H1KVX_20261204.md $K/items_x.json | cut -c1-16
$PY $K/h1kvx_gen.py $K/items_x.json $RUNDIR/gen cuda > $RUNDIR/gen.log 2>&1 || res INCONCLUSIVE "generation rc $?"
grep -q '^DONE' $RUNDIR/gen.log || res INCONCLUSIVE "generation incomplete"
T1=$(date +%s)
timeout 9000 $S/cpu.sh $H/h1_score.py $K/items_x.json $RUNDIR/gen/results.json $N/H1KVX_scores.json > $RUNDIR/score.log 2>&1
grep -q H1_SCORE_DONE $RUNDIR/score.log || res INCONCLUSIVE "scoring incomplete"
python3 -c "
import json
a = json.load(open('$N/H1KV_scores.json'))['records']; b = json.load(open('$N/H1KVX_scores.json'))['records']
json.dump({'records': a + b}, open('$RUNDIR/kv_all_scores.json', 'w'), ensure_ascii=False)"
timeout 900 $S/cpu.sh $K/h1kv_summary.py $K/items_x.json $H/realcal.json $N/H1_scores.json $RUNDIR/kv_all_scores.json $N/H1KVX > $RUNDIR/summary.log 2>&1
grep -q H1KV_SUMMARY_DONE $RUNDIR/summary.log || res INCONCLUSIVE "summary failed"
# sensitivity: new pairs only (descriptive)
python3 -c "
import json
it = json.load(open('$K/items_x.json'))
for p in it['pairs']:
    if p.get('sub2x2') and not p.get('x_new'): p['sub2x2'] = False
json.dump(it, open('$RUNDIR/items_newonly.json', 'w'), ensure_ascii=False)"
timeout 900 $S/cpu.sh $K/h1kv_summary.py $RUNDIR/items_newonly.json $H/realcal.json $N/H1_scores.json $RUNDIR/kv_all_scores.json $N/H1KVX_newonly > $RUNDIR/summary_newonly.log 2>&1
T2=$(date +%s)
python3 -c "
import json
o = json.load(open('$N/H1KVX.json'))
json.dump({'status': 'COMPLETE', 'readings': o['readings'], 'n_pairs': o['n_pairs'], 'gen_wall_s': $T1 - $T0, 'job_wall_s': $T2 - $T0,
           'outputs': ['$N/H1KVX.txt', '$N/H1KVX.json', '$N/H1KVX_newonly.txt']}, open('$RUNDIR/results.json', 'w'), indent=1, ensure_ascii=False)"
echo JOB_DONE
