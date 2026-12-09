#!/bin/bash
# H1-reuse-gen (worker A main lane): generation only, NO training. $1 = run dir.
# In-job preflight (inputs; one text per phase at 40 frames; scorer on 4 records) with timeouts -> {"status":"PREFLIGHT_FAILED"} + exit 0.
# Then h1_gen.py in priority order with a generation budget (GEN_BUDGET_S, default 4800 s from job start), then the
# probe/recogniser scoring is launched DETACHED on CPU -> regression/night/H1_scores.{json,log} (H1_SCORE_DONE).
# SMOKE=1 (CPU smoke of this exact script): DEVICE=cpu, 1 text per phase, 40 frames, outputs under the run dir only.
set +e
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs   # pinned: main lane (two lanes are active on this host)
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
S=/home/gabriele/fable-upb-staging; H=$S/regression/reuse_h1; N=$S/regression/night; RUNDIR=$1
DEV=${DEVICE:-cuda}; T0=$(date +%s); export JOB_T0=$T0 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false; mkdir -p $RUNDIR
MAXT=""; SC=""
if [ -n "${SMOKE:-}" ]; then N=$RUNDIR/night; export MAX_FRAMES=40; MAXT="--max-texts 1"; SC="--max-records 8"; fi
mkdir -p $N
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; exit 0; }
echo "items sha256 $(sha256sum $H/items.json | cut -c1-16)  realcal $(sha256sum $H/realcal.json | cut -c1-16)  prereg $(sha256sum $H/PREREG_H1_20261204.md | cut -c1-16)"
python3 - <<EOF || pf inputs
import json, os, sys
it = json.load(open("$H/items.json"))
need = ["$S/checkpoints/kab1b_deltas/lora/delta_004000.safetensors", "$S/checkpoints/20261201/bundles/UPB-23-seed1/cpe_checkpoint.safetensors",
        "$RUNS/KR2-kab-realign800-20261204T035235Z/cpe_checkpoint.safetensors", "$RUNS/KR3-kab-realign-replayonly800-20261204T041244Z/cpe_checkpoint.safetensors",
        "$H/realcal.json", "$H/PREREG_H1_20261204.md", "$N/KR4_probes.json" if not "${SMOKE:-}" else "$S/regression/night/KR4_probes.json"]
need += [t["prompt_audio"] for t in it["texts"]] + [t["real_audio"] for t in it["texts"]] + [p["kab_voice"] for p in it["pairs"] if p.get("sub2x2")]
bad = sorted({p for p in need if not os.path.isfile(p) or os.path.getsize(p) < 1000})
print("texts", len(it["texts"]), "pairs", len(it["pairs"]), "missing", len(bad), bad[:3]); sys.exit(1 if bad else 0)
EOF
MAX_FRAMES=40 GEN_BUDGET_S=100000 timeout 1500 $PY $H/h1_gen.py $H/items.json $RUNDIR/preflight $DEV --max-texts 1 > $RUNDIR/preflight.log 2>&1 || pf generation
grep -q "^DONE" $RUNDIR/preflight.log || pf generation_incomplete
timeout 900 $S/cpu.sh $H/h1_score.py $H/items.json $RUNDIR/preflight/results.json $RUNDIR/preflight/scores.json --max-records 4 >> $RUNDIR/preflight.log 2>&1 || pf scorer
grep -q H1_SCORE_DONE $RUNDIR/preflight.log || pf scorer_incomplete
echo PREFLIGHT_OK
T1=$(date +%s)
$PY $H/h1_gen.py $H/items.json $RUNDIR/gen $DEV $MAXT > $RUNDIR/gen.log 2>&1; GRC=$?; tail -3 $RUNDIR/gen.log
T2=$(date +%s)
if [ $GRC -ne 0 ] || [ ! -s $RUNDIR/gen/results.json ]; then
  python3 -c "import json;json.dump({'status':'INCONCLUSIVE','note':'generation failed rc $GRC','job_start':$T0,'gen_start':$T1,'job_end':$T2,'gpu_wall_s':$T2-$T0},open('$RUNDIR/results.json','w'),indent=1)"; exit 0; fi
setsid nohup bash -c "$S/cpu.sh $H/h1_score.py $H/items.json $RUNDIR/gen/results.json $N/H1_scores.json $SC" > $N/H1_scores.log 2>&1 < /dev/null &
PID=$!; echo "detached scoring pid $PID -> $N/H1_scores.json"
T3=$(date +%s)
python3 - <<EOF
import json
g = json.load(open("$RUNDIR/gen/results.json"))
json.dump({"status": "COMPLETE", "n_records": g["n_records"], "stopped": g["stopped"], "not_generated": g["not_generated"], "budget_s": g["budget_s"],
           "job_start": $T0, "gen_start": $T1, "gen_end": $T2, "job_end": $T3, "gen_s": $T2 - $T1, "gpu_wall_s": $T3 - $T0,
           "detached_scoring_pid": $PID, "outputs": ["$N/H1_scores.json", "$N/H1_scores.log"],
           "note": "probe / recogniser scoring continues detached on CPU; H1_SCORE_DONE in the log; H1-reuse-summary waits for it"},
          open("$RUNDIR/results.json", "w"), indent=1)
EOF
echo JOB_DONE
