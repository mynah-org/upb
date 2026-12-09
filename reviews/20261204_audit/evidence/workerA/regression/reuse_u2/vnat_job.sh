#!/bin/bash
# V-NAT (co-review follow-up) on worker A lane 2: natural same-speaker prompt crossover on the H1KV-x host pairs.
# Generation only (GPU; u2_gen.py with U2_PHASES=vnat, the prompt per text and condition from vnat/sel/map.json, budget
# GEN_BUDGET_S from job start), scoring with the unchanged H1 scorer (CPU), then the readout vnat_summary.py.
# Host-voice cells are re-used from H1_scores (same code, seed, scorer). $1 = run dir. Outputs regression/night/VNAT*.
# Pre-registered: regression/reuse_u2/PREREG_VNAT.md.
set +e
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
S=/home/gabriele/fable-upb-staging; H=$S/regression/reuse_h1; K=$S/regression/reuse_h1kv; U=$S/regression/reuse_u2; N=$S/regression/night; RUNDIR=$1
SEL=$U/vnat/sel
T0=$(date +%s); export JOB_T0=$T0 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false GEN_BUDGET_S=${GEN_BUDGET_S:-3900} U2_PHASES=vnat VNAT_MAP=$SEL/map.json
mkdir -p $RUNDIR
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2]},open('$RUNDIR/results.json','w'),indent=1)" "$1" "$2"; exit 0; }
for f in $N/H1_scores.json $K/items_x.json $H/realcal.json $U/u2_gen.py $U/vnat_summary.py $U/PREREG_VNAT.md $SEL/map.json $SEL/selection.json; do
  [ -s $f ] || res PREFLIGHT_FAILED "missing $f"; done
for f in $N/VNAT_scores.json $N/VNAT.txt $N/VNAT.json $RUNDIR/gen; do [ -e $f ] && res PREFLIGHT_FAILED "output_exists $f"; done
python3 - <<EOF || res PREFLIGHT_FAILED "prompt files missing"
import json, os, sys
m = json.load(open("$SEL/map.json")); ps = {p for t in m["texts"].values() for p in t.values()}
bad = [p for p in ps if not os.path.isfile(p)]; print("texts", len(m["texts"]), "prompt files", len(ps), "missing", len(bad)); sys.exit(1 if bad else 0)
EOF
sha256sum $U/u2_gen.py $U/vnat_summary.py $U/PREREG_VNAT.md $K/items_x.json $SEL/map.json | cut -c1-16
MAX_FRAMES=40 timeout 900 $PY $U/u2_gen.py $K/items_x.json $RUNDIR/preflight cuda --max-texts 1 > $RUNDIR/preflight.log 2>&1 || res PREFLIGHT_FAILED "generation preflight rc $?"
grep -q '^DONE' $RUNDIR/preflight.log || res PREFLIGHT_FAILED "generation preflight incomplete"
echo PREFLIGHT_OK
$PY $U/u2_gen.py $K/items_x.json $RUNDIR/gen cuda > $RUNDIR/gen.log 2>&1 || res INCONCLUSIVE "generation rc $?"
grep -q '^DONE' $RUNDIR/gen.log || res INCONCLUSIVE "generation incomplete"
T1=$(date +%s)
timeout 10800 $S/cpu.sh $H/h1_score.py $K/items_x.json $RUNDIR/gen/results.json $N/VNAT_scores.json > $RUNDIR/score.log 2>&1
grep -q H1_SCORE_DONE $RUNDIR/score.log || res INCONCLUSIVE "scoring incomplete"
timeout 900 $S/cpu.sh $U/vnat_summary.py $K/items_x.json $H/realcal.json $SEL/map.json $SEL/selection.json $N/VNAT $N/H1_scores.json $N/VNAT_scores.json > $RUNDIR/summary.log 2>&1
grep -q VNAT_SUMMARY_DONE $RUNDIR/summary.log || res INCONCLUSIVE "summary failed"
T2=$(date +%s)
python3 -c "
import json
o = json.load(open('$N/VNAT.json')); g = json.load(open('$RUNDIR/gen/results.json'))
json.dump({'status': 'COMPLETE', 'readings': o['readings'], 'gen_wall_s': $T1 - $T0, 'job_wall_s': $T2 - $T0,
           'not_generated': g.get('not_generated'), 'outputs': ['$N/VNAT.txt', '$N/VNAT.json', '$N/VNAT_scores.json']},
          open('$RUNDIR/results.json', 'w'), indent=1, ensure_ascii=False)"
echo JOB_DONE
