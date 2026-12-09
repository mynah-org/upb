#!/bin/bash
# U2 (worker A main lane; roadmap U2): voice-prompt decomposition on the H1KV-x pairs. Generation only (GPU, no training)
# of the scrambled-prompt cells (u2_gen.py = h1kvx_gen.py with PHASES + scrambled-voice remap), scoring with the unchanged
# H1 scorer (CPU, synchronous), then the pre-registered readout u2_summary.py. Intact cells are re-used from
# H1_scores (host voice) and H1KV_scores + H1KVX_scores (Kabyle voice). $1 = run dir. Outputs regression/night/U2*.
# SMOKE=1: DEVICE=cpu, 1 text per phase, MAX_FRAMES=40, outputs under the run dir only.
set +e
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs   # pinned: main lane (KR2 / KR3 encoders live here)
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
S=/home/gabriele/fable-upb-staging; H=$S/regression/reuse_h1; K=$S/regression/reuse_h1kv; U=$S/regression/reuse_u2; N=$S/regression/night; RUNDIR=$1
NI=$N   # inputs always from the real night dir
T0=$(date +%s); export JOB_T0=$T0 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false GEN_BUDGET_S=${GEN_BUDGET_S:-3300}; mkdir -p $RUNDIR
DEV=${DEVICE:-cuda}; XT=""; SC=""
if [ -n "${SMOKE:-}" ]; then N=$RUNDIR/night; mkdir -p $N; export MAX_FRAMES=40; XT="--max-texts 1"; fi
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2]},open('$RUNDIR/results.json','w'),indent=1)" "$1" "$2"; exit 0; }
for f in $NI/H1_scores.json $NI/H1KV_scores.json $K/items_x.json $H/realcal.json $U/u2_gen.py $U/u2_summary.py $U/prompts/map.json $U/manip.json $U/PREREG_U2_20261204.md; do
  [ -s $f ] || res PREFLIGHT_FAILED "missing $f"; done
KVX=$NI/H1KVX_scores.json; [ -s $KVX ] || { [ -n "${SMOKE:-}" ] && KVX="" || res PREFLIGHT_FAILED "missing $NI/H1KVX_scores.json (H1KVX not finished)"; }
for f in $N/U2_scores.json $N/U2.txt $N/U2.json; do [ -e $f ] && res PREFLIGHT_FAILED "output_exists $f"; done
python3 - <<EOF || res PREFLIGHT_FAILED "scrambled prompt files missing"
import json, os, sys
m = json.load(open("$U/prompts/map.json")); bad = [v for lv in ("scr", "fine") for v in m[lv].values() if not os.path.isfile(v)]
print("scrambled files", sum(len(m[lv]) for lv in ("scr", "fine")), "missing", len(bad)); sys.exit(1 if bad else 0)
EOF
sha256sum $U/u2_summary.py $U/PREREG_U2_20261204.md $K/items_x.json $U/prompts/map.json | cut -c1-16
$PY $U/u2_gen.py $K/items_x.json $RUNDIR/gen $DEV $XT > $RUNDIR/gen.log 2>&1 || res INCONCLUSIVE "generation rc $?"
grep -q '^DONE' $RUNDIR/gen.log || res INCONCLUSIVE "generation incomplete"
T1=$(date +%s)
timeout 10800 $S/cpu.sh $H/h1_score.py $K/items_x.json $RUNDIR/gen/results.json $N/U2_scores.json > $RUNDIR/score.log 2>&1
grep -q H1_SCORE_DONE $RUNDIR/score.log || res INCONCLUSIVE "scoring incomplete"
timeout 900 $S/cpu.sh $U/u2_summary.py $K/items_x.json $H/realcal.json $U/manip.json $N/U2 $NI/H1_scores.json $NI/H1KV_scores.json $KVX $N/U2_scores.json > $RUNDIR/summary.log 2>&1
grep -q U2_SUMMARY_DONE $RUNDIR/summary.log || res INCONCLUSIVE "summary failed"
T2=$(date +%s)
python3 -c "
import json
o = json.load(open('$N/U2.json')); g = json.load(open('$RUNDIR/gen/results.json'))
json.dump({'status': 'COMPLETE', 'readings': o['readings'], 'n_pairs': o.get('n_pairs'), 'gen_wall_s': $T1 - $T0, 'job_wall_s': $T2 - $T0,
           'not_generated': g.get('not_generated'), 'outputs': ['$N/U2.txt', '$N/U2.json', '$N/U2_scores.json']},
          open('$RUNDIR/results.json', 'w'), indent=1, ensure_ascii=False)"
echo JOB_DONE
