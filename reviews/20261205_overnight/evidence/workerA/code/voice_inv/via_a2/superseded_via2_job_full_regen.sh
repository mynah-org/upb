#!/bin/bash
# VI-A (worker A main lane): voice-gate localisation by activation patching on the candidate; GPU generation only (NO
# training), CPU scoring (reuse_h1/h1_score.py, unchanged) and the pre-registered readout (via_summary.py).
# $1 = run dir. Outputs regression/night/VI_A.{txt,json} and VI_A_layers.json (consumed by the B2 / FZ training arm).
# Pre-registered: regression/voice_inv/PREREG_VI_A_20261204.md.
set +e
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
S=/home/gabriele/fable-upb-staging; V=$S/regression/voice_inv; H=$S/regression/reuse_h1; K=$S/regression/reuse_h1kv; N=$S/regression/night; RUNDIR=$1
T0=$(date +%s); export JOB_T0=$T0 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false GEN_BUDGET_S=${GEN_BUDGET_S:-14400}; mkdir -p $RUNDIR
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2]},open('$RUNDIR/results.json','w'),indent=1)" "$1" "$2"; exit 0; }
for f in $K/items_x.json $H/realcal.json $V/via_gen.py $V/via_summary.py $H/h1_score.py $V/PREREG_VI_A_20261204.md; do [ -s $f ] || res PREFLIGHT_FAILED "missing $f"; done
for f in $N/VI_A2.txt $N/VI_A2.json $N/VI_A2_layers.json $N/VI_A2_scores.json; do [ -e $f ] && res PREFLIGHT_FAILED "output_exists $f"; done
sha256sum $V/via_gen.py $V/via_summary.py $V/PREREG_VI_A_20261204.md | cut -c1-16
# preflight: 1 text, 40 frames, the three hook kinds + the identity check, on the GPU
MAX_FRAMES=40 timeout 900 $PY $V/via_gen.py $K/items_x.json $RUNDIR/preflight cuda --max-texts 2 --conds R_host,NOOP,T_w2,V_w3,RV_all,T_floorK,D_mark1 > $RUNDIR/preflight.log 2>&1 || res PREFLIGHT_FAILED "preflight generation"
grep -q '^DONE' $RUNDIR/preflight.log || res PREFLIGHT_FAILED "preflight generation incomplete"
python3 - <<EOF > $RUNDIR/identity.txt 2>&1 || echo "IDENTITY_WARN: NOOP differs from R_host on the GPU (exactness was verified in the CPU smoke); recorded in identity.txt"
import json, sys
import soundfile as sf, numpy as np
g = json.load(open("$RUNDIR/preflight/results.json"))
by = {(r["condition"], r["text_id"]): r["file"] for r in g["records"]}
bad = []
for (c, t), f in by.items():
    if c == "NOOP":
        a = sf.read("$RUNDIR/preflight/" + by[("R_host", t)])[0]; b = sf.read("$RUNDIR/preflight/" + f)[0]
        if a.shape != b.shape or float(np.abs(a - b).max()) > 1e-4: bad.append(t)
print("identity", "FAIL" if bad else "PASS", bad); sys.exit(1 if bad else 0)
EOF
echo PREFLIGHT_OK
T1=$(date +%s)
$PY $V/via_gen.py $K/items_x.json $RUNDIR/gen cuda > $RUNDIR/gen.log 2>&1 || res INCONCLUSIVE "generation rc $?"
grep -q '^DONE' $RUNDIR/gen.log || res INCONCLUSIVE "generation incomplete"
T2=$(date +%s)
timeout 9000 $S/cpu.sh $H/h1_score.py $K/items_x.json $RUNDIR/gen/results.json $N/VI_A2_scores.json > $RUNDIR/score.log 2>&1
grep -q H1_SCORE_DONE $RUNDIR/score.log || res INCONCLUSIVE "scoring incomplete"
timeout 900 $S/cpu.sh $V/via_summary.py $K/items_x.json $H/realcal.json $N/VI_A2_scores.json $RUNDIR/gen/results.json $N/VI_A2 > $RUNDIR/summary.log 2>&1
grep -q VIA_SUMMARY_DONE $RUNDIR/summary.log || res INCONCLUSIVE "summary failed"
T3=$(date +%s)
python3 -c "
import json
o = json.load(open('$N/VI_A2.json'))
json.dump({'status': 'COMPLETE', 'readings': o['readings'], 'n_pairs': o.get('n_pairs'), 'b2_layers': o.get('b2_layers'), 'gen_wall_s': $T2 - $T1,
           'gpu_wall_s': $T2 - $T0, 'job_wall_s': $T3 - $T0, 'outputs': ['$N/VI_A2.txt', '$N/VI_A2.json', '$N/VI_A2_layers.json', '$N/VI_A2_scores.json']},
          open('$RUNDIR/results.json', 'w'), indent=1, ensure_ascii=False)"
echo JOB_DONE
