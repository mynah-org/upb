#!/bin/bash
# V0 (co-review) on worker A lane 2: pharyngealized-column toggle on the U3-ho encoder. GPU generation only, then CPU
# probe scoring and the readout -> regression/night/VI_V0.{txt,json}. $1 run dir. Pre-registered: regression/voice_inv/PREREG_V0_20261204.md.
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
S=/home/gabriele/fable-upb-staging; V=$S/regression/voice_inv; N=$S/regression/night; RUNDIR=$1; mkdir -p $RUNDIR; T0=$(date +%s)
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; exit 0; }
for f in $N/VI_V0.txt $N/VI_V0.json $N/VI_V0_probes.json; do [ -e $f ] && pf "output_exists $f"; done
MAX_FRAMES=40 timeout 900 $PY $V/v0_gen.py $RUNDIR/preflight cuda 1 > $RUNDIR/preflight.log 2>&1 || pf generation
grep -q "^DONE" $RUNDIR/preflight.log || pf generation_incomplete
echo PREFLIGHT_OK
$PY $V/v0_gen.py $RUNDIR/gen cuda 100 > $RUNDIR/gen.log 2>&1; grep -q "^DONE" $RUNDIR/gen.log || pf generation_failed
T1=$(date +%s)
timeout 7200 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $RUNDIR/gen/results.json $N/VI_V0_probes.json --plan $S/run/kab1b/plan.json \
  --manifest $S/run/kab1b/kab_train.jsonl --manifest $S/run/kab1b/kab_eval.jsonl --threads 6 > $RUNDIR/score.log 2>&1
grep -q KAB_PROBE_SCORE_DONE $RUNDIR/score.log || pf scoring
$S/cpu.sh $V/v0_an.py $N/VI_V0_probes.json $N/VI_V0 > $RUNDIR/an.log 2>&1; grep -q V0_AN_DONE $RUNDIR/an.log || pf analysis
python3 -c "
import json; o = json.load(open('$N/VI_V0.json'))
json.dump({'status': 'COMPLETE', 'readings': o['readings'], 'gpu_wall_s': $T1 - $T0, 'outputs': ['$N/VI_V0.txt', '$N/VI_V0.json']}, open('$RUNDIR/results.json', 'w'), indent=1, ensure_ascii=False)"
echo JOB_DONE
