#!/bin/bash
# Queue job: Tamil early-stop test. $1 = run dir. Preflight (one known-failing pair must reproduce: base 15 frames,
# lora4000 1 frame) -> full generation -> recogniser scoring (GPU) -> detached CPU tail: Tamil probes + analyse.py.
source /home/gabriele/fable-upb-staging/jobs/common.sh
RUNDIR=$1; T=/home/gabriele/fable-upb-staging/regression/ta_eos; B=/home/gabriele/fable-upb-staging/run/ta3
mkdir -p $RUNDIR
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUNDIR/results.json','w'))"; exit 0; }
ARGS=(--model-dir $M --pocket-root $P --phoneme-root $R --plan $B/plan.json --eval-manifest $B/eval.jsonl --items $T/items.json --n-bins 4006 --device cuda)
timeout 900 $PY $T/eos_early_gen.py "${ARGS[@]}" --preflight --out $RUNDIR/preflight > $RUNDIR/preflight.log 2>&1 || pf generate
python3 - "$RUNDIR/preflight/results.json" <<'EOF' || pf reproduce
import json, sys
r = {x["model"]: x["frames"] for x in json.load(open(sys.argv[1]))["records"]}
print("preflight frames", r)
sys.exit(0 if r.get("base", 0) > 5 and r.get("lora4000", 99) <= 2 else 1)
EOF
echo PREFLIGHT_OK
G=$RUNDIR/gen
$PY $T/eos_early_gen.py "${ARGS[@]}" --out $G | tail -3
$PY $X/bin/score_recognition.py --results $G/results.json --ctc-model-dir $CTC --reference-model base --device cuda --out $G/per.json | tail -3 || [ $? -eq 3 ]
python3 -c "import json;json.dump({'status':'COMPLETE','gen':'$G'},open('$RUNDIR/results.json','w'))"
# CPU tail, detached so the GPU slot is released: probes then the pre-registered analysis
setsid nohup bash -c "/home/gabriele/fable-upb-staging/cpu.sh /home/gabriele/fable-upb-staging/regression/ssl_probe_score.py $G/results.json /home/gabriele/fable-upb-staging/regression/ta_acq/ssl_probe_v2 /home/gabriele/fable-upb-staging/run/ta2/ta_train_used.jsonl $G/probes.json > $G/probes.log 2>&1; /home/gabriele/fable-upb-staging/cpu.sh $T/analyse.py $G $T/verdict > $T/verdict.log 2>&1" > /dev/null 2>&1 < /dev/null &
echo DONE
