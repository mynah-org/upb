#!/bin/bash
# KR1 / KR4 Kabyle access readout. $1 run dir, $2 tag (KR1|KR4), then NAME=QUEUE_ID or NAME=/abs/encoder/dir ...
# env IFACES (see kab_access.py), ITEMS (per role, default 100). Generation on the GPU (main lane), then the calibrated probe
# scoring is launched DETACHED on CPU (3 threads) -> regression/night/<tag>_probes.json; for KR4 the detached chain then
# waits for KR1's probes and writes regression/night/KR4_kab_realign.{txt,json}.
# SMOKE=1 (CPU smoke of this exact script): DEVICE=cpu, 1 item per role, 40 frames, outputs under the run dir only.
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs   # pinned: two lanes are active on this host
S=/home/gabriele/fable-upb-staging; KR=$S/regression/kab_realign; N=$S/regression/night; RUNDIR=$1; TAG=$2; shift 2
DEV=${DEVICE:-cuda}; T0=$(date +%s); mkdir -p $RUNDIR
[ -n "${SMOKE:-}" ] && { N=${SMOKE_NIGHT:-$RUNDIR/night}; ITEMS=1; export MAX_FRAMES=40; }
mkdir -p $N
ENC=""
for spec in "$@"; do n=${spec%%=*}; v=${spec#*=}; if [ -d "$v" ]; then d=$v; else d=$(latest $v); fi
  if [ -n "$d" ] && [ -f "$d/cpe_checkpoint.safetensors" ]; then ENC="$ENC $n=$d"; else echo "SKIPPED encoder $n ($v)"; fi; done
export ENCODERS="$ENC" OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
echo "encoders:$ENC  ifaces: ${IFACES:-default}"
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; exit 0; }
# ---- preflight: inputs, 1 item per role through every requested condition (short), probe scorer imports
python3 - <<EOF || pf inputs
import json, os, sys
need = ["$S/checkpoints/kab1b_deltas/lora/delta_004000.safetensors", "$S/run/kab1b/plan.json", "$S/run/kab1b/kab_eval.jsonl", "$S/run/kab1b/kab_train.jsonl",
        "$S/regression/kab_acq/kab_calibration_summary.json", "$S/regression/kab_acq/probe_L12_neutral/probe_ħ_h_L12.npz", "$S/checkpoints/20261201/bundles/UPB-23-seed1/cpe_checkpoint.safetensors"]
bad = [p for p in need if not os.path.isfile(p)]
bad += [r["audio"] for r in map(json.loads, open("$S/run/kab1b/kab_eval.jsonl")) if not os.path.isfile(r["audio"])]
print("missing", len(bad), bad[:3]); sys.exit(1 if bad else 0)
EOF
MAX_FRAMES=40 timeout 900 $PY $KR/kab_access.py $RUNDIR/preflight $DEV 1 > $RUNDIR/preflight.log 2>&1 || pf generation
grep -q "^DONE" $RUNDIR/preflight.log || pf generation_incomplete
timeout 900 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $RUNDIR/preflight/results.json $RUNDIR/preflight/probes.json --plan $S/run/kab1b/plan.json \
  --manifest $S/run/kab1b/kab_train.jsonl --manifest $S/run/kab1b/kab_eval.jsonl --threads 3 --max-items 4 >> $RUNDIR/preflight.log 2>&1 || pf probe_scorer
echo PREFLIGHT_OK
# ---- generation
T1=$(date +%s)
$PY $KR/kab_access.py $RUNDIR/gen $DEV ${ITEMS:-100} > $RUNDIR/gen.log 2>&1; GRC=$?; tail -2 $RUNDIR/gen.log
T2=$(date +%s)
if [ $GRC -ne 0 ] || [ ! -s $RUNDIR/gen/results.json ]; then
  python3 -c "import json;json.dump({'status':'INCONCLUSIVE','note':'generation failed rc $GRC','job_start':$T0,'gen_start':$T1,'job_end':$T2,'gpu_wall_s':$T2-$T0},open('$RUNDIR/results.json','w'),indent=1)"; exit 0; fi
# ---- detached CPU scoring (and, for KR4, the access readout)
OUTP=$N/${TAG}_probes.json
if [ "$TAG" = KR4 ]; then
  CHAIN="$S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $RUNDIR/gen/results.json $OUTP --plan $S/run/kab1b/plan.json --manifest $S/run/kab1b/kab_train.jsonl --manifest $S/run/kab1b/kab_eval.jsonl --threads 3;
    for i in \$(seq 1 120); do grep -q KAB_PROBE_SCORE_DONE $N/KR1_probes.log 2>/dev/null && break; sleep 60; done;
    $S/cpu.sh $KR/kab_access_an.py $N/KR1_probes.json $OUTP $N/KR4_kab_realign; echo KR4_CHAIN_DONE"
else
  CHAIN="$S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $RUNDIR/gen/results.json $OUTP --plan $S/run/kab1b/plan.json --manifest $S/run/kab1b/kab_train.jsonl --manifest $S/run/kab1b/kab_eval.jsonl --threads 3"
fi
setsid nohup bash -c "$CHAIN" > $N/${TAG}_probes.log 2>&1 < /dev/null &
PID=$!; echo "detached scoring pid $PID -> $OUTP"
T3=$(date +%s)
python3 - <<EOF
import json
g = json.load(open("$RUNDIR/gen/results.json"))
json.dump({"status": "COMPLETE", "tag": "$TAG", "encoders": "$ENC".split(), "ifaces": "${IFACES:-}", "items": g["items"], "items_by_role": g["items_by_role"],
           "models": g["models"], "skipped_text_sides": g["skipped_text_sides"], "records": len(g["records"]), "generation_s": g["generation_s"],
           "job_start": $T0, "gen_start": $T1, "gen_end": $T2, "job_end": $T3, "gpu_wall_s": $T3 - $T0,
           "detached_scoring_pid": $PID, "outputs": ["$OUTP", "$N/${TAG}_probes.log"] + (["$N/KR4_kab_realign.txt", "$N/KR4_kab_realign.json"] if "$TAG" == "KR4" else []),
           "note": "probe scoring continues detached on CPU; KAB_PROBE_SCORE_DONE in the log"}, open("$RUNDIR/results.json", "w"), indent=1)
EOF
