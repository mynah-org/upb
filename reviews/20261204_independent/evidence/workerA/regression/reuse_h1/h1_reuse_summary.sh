#!/bin/bash
# H1-reuse-summary (CPU only): waits (<= WAIT_MIN, default 240 min) for the detached scoring of H1-reuse-gen, then writes
# regression/night/H1_reuse.{txt,json} with the pre-registered rule. $1 = run dir. SMOKE=1: env GEN_RUN = the smoke gen run dir.
set +e
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs   # pinned: main lane
S=/home/gabriele/fable-upb-staging; H=$S/regression/reuse_h1; N=$S/regression/night; RUNDIR=$1; mkdir -p $RUNDIR
KR4P=$S/regression/night/KR4_probes.json
if [ -n "${SMOKE:-}" ]; then N=${GEN_RUN}/night; fi
G=${GEN_RUN:-$( { ls -d $RUNS/H1-reuse-gen-2* 2>/dev/null || true; } | sort | tail -1)}
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2],'gen_run':'$G'},open('$RUNDIR/results.json','w'),indent=1)" "$1" "$2"; exit 0; }
[ -n "$G" ] && [ -f $G/results.json ] || res INCONCLUSIVE "no H1-reuse-gen run dir / results"
python3 -c "import json,sys;sys.exit(0 if json.load(open('$G/results.json')).get('status')=='COMPLETE' else 1)" || res INCONCLUSIVE "generation job not COMPLETE: $(cat $G/results.json | head -c 300)"
for i in $(seq 1 ${WAIT_MIN:-240}); do grep -q H1_SCORE_DONE $N/H1_scores.log 2>/dev/null && break; sleep 60; done
grep -q H1_SCORE_DONE $N/H1_scores.log 2>/dev/null || res INCONCLUSIVE "scoring did not finish within the wait; see $N/H1_scores.log"
timeout 1800 $S/cpu.sh $H/h1_summary.py $H/items.json $H/realcal.json $N/H1_scores.json $KR4P $G/results.json $N/H1_reuse > $RUNDIR/summary.log 2>&1
grep -q H1_SUMMARY_DONE $RUNDIR/summary.log || res INCONCLUSIVE "summary failed; see summary.log"
python3 -c "
import json
o = json.load(open('$N/H1_reuse.json'))
json.dump({'status': 'COMPLETE', 'gen_run': '$G', 'outputs': ['$N/H1_reuse.txt', '$N/H1_reuse.json'],
           'verdicts': {k: v['verdict'] for k, v in o['contrasts'].items()}, 'x2x2': o['x2x2'].get('reading')}, open('$RUNDIR/results.json', 'w'), indent=1, ensure_ascii=False)"
echo JOB_DONE
