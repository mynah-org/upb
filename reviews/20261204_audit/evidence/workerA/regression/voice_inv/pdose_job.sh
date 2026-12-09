#!/bin/bash
# P-DOSE (co-review follow-up) on worker A lane 2: single-position `pharyngealized` dose on the U3-ho encoder + adapted
# Kabyle backbone (V0 system). GPU generation only (v0_gen.py --design pdose, budget GEN_BUDGET_S from job start), then
# CPU probe scoring with the token export, then the readout pdose_an.py (+ the V0 paired transition table from the
# token-level re-score in pdose/v0_recovery). $1 run dir. Pre-registered: regression/voice_inv/PREREG_PDOSE.md.
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
S=/home/gabriele/fable-upb-staging; V=$S/regression/voice_inv; N=$S/regression/night; RUNDIR=$1; mkdir -p $RUNDIR
T0=$(date +%s); export JOB_T0=$T0 GEN_BUDGET_S=${GEN_BUDGET_S:-3300} OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; exit 0; }
inc() { echo "INCONCLUSIVE: $1"; python3 -c "import json,sys;json.dump({'status':'INCONCLUSIVE','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; exit 0; }
for f in $N/PDOSE.txt $N/PDOSE.json $N/PDOSE_probes.json $N/PDOSE_tokens.jsonl $N/PDOSE_acoustic.json $N/PDOSE_acoustic.txt $RUNDIR/gen; do [ -e $f ] && pf "output_exists $f"; done
for f in $V/PREREG_PDOSE.md $V/pdose_design.py $V/pdose_an.py $V/pdose_acoustic.py $V/v0_gen.py $S/regression/kab_acq/kab_probe_score.py; do [ -s $f ] || pf "missing $f"; done
sha256sum $V/PREREG_PDOSE.md $V/pdose_design.py $V/pdose_an.py $V/pdose_acoustic.py $V/v0_gen.py $S/regression/kab_acq/kab_probe_score.py | cut -c1-16
MAX_FRAMES=40 PDOSE_MAX_ITEMS=1 PDOSE_ONLY=d1.00,literal timeout 900 $PY $V/v0_gen.py $RUNDIR/preflight cuda 30 --design pdose > $RUNDIR/preflight.log 2>&1 || pf generation
grep -q "^DONE" $RUNDIR/preflight.log || pf generation_incomplete
echo PREFLIGHT_OK
$PY $V/v0_gen.py $RUNDIR/gen cuda 1000 --design pdose > $RUNDIR/gen.log 2>&1; grep -q "^DONE" $RUNDIR/gen.log || inc generation_failed
T1=$(date +%s)
timeout 10800 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $RUNDIR/gen/results.json $N/PDOSE_probes.json --plan $S/run/kab1b/plan.json \
  --manifest $S/run/kab1b/kab_train.jsonl --manifest $S/run/kab1b/kab_eval.jsonl --threads 6 --tokens-out $N/PDOSE_tokens.jsonl > $RUNDIR/score.log 2>&1
grep -q KAB_PROBE_SCORE_DONE $RUNDIR/score.log || inc scoring
timeout 7200 $S/cpu.sh $V/pdose_acoustic.py $RUNDIR/gen/results.json $N/PDOSE_tokens.jsonl $N/PDOSE_acoustic > $RUNDIR/acoustic.log 2>&1
XA=""; grep -q PDOSE_ACOUSTIC_DONE $RUNDIR/acoustic.log && XA="--acoustic $N/PDOSE_acoustic.json"
V0R=$V/pdose/v0_recovery; V0RES=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1b/runs/VI-V0-pharyngealized-toggle-20261204T130613Z/gen/results.json
XV=""; [ -s $V0R/v0_tokens.jsonl ] && grep -q KAB_PROBE_SCORE_DONE $V0R/score.log && XV="--v0 $V0RES $V0R/v0_tokens.jsonl $N/VI_V0_probes.json"
$S/cpu.sh $V/pdose_an.py $RUNDIR/gen/results.json $N/PDOSE_tokens.jsonl $N/PDOSE $XV $XA > $RUNDIR/an.log 2>&1; grep -q PDOSE_AN_DONE $RUNDIR/an.log || inc analysis
python3 -c "
import json; o = json.load(open('$N/PDOSE.json')); g = json.load(open('$RUNDIR/gen/results.json'))
json.dump({'status': 'COMPLETE', 'readings': o['readings'], 'n_items': o['n_items'], 'not_generated': g.get('not_generated'),
           'gpu_wall_s': $T1 - $T0, 'acoustic': bool('$XA'), 'outputs': ['$N/PDOSE.txt', '$N/PDOSE.json', '$N/PDOSE_acoustic.json', '$N/PDOSE_probes.json', '$N/PDOSE_tokens.jsonl']},
          open('$RUNDIR/results.json', 'w'), indent=1, ensure_ascii=False)"
echo JOB_DONE
