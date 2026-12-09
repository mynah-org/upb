#!/bin/bash
# U3 (= Q5) evaluation: the KR4 access readout generation (regression/kab_realign/kab_access.py, unchanged: same 300
# Kabyle items, same prompts, seed 11, null language) on the Kabyle-adapted backbone with the U3 encoders, then the
# calibrated probe scoring (kab_probe_score.py, unchanged; synchronous) and the pre-registered readout u3_an.py
# (ceiling = KR2 kab+realign from KR4r's probes, floor = kab+upb from KR1's probes; same items, prompts, seed, scorer).
# $1 run dir. Encoders: queue ids U3-ho-realign800, U3-sh-realign800, U3-ne-realign800 (lane 2 runs; a missing or failed
# one is skipped and named). Outputs regression/night/U3_holdout.{txt,json}, U3_probes.{json,log}; refuses to overwrite.
# SMOKE=1: DEVICE=cpu, 1 item per role, 40 frames, smoke encoders, outputs under the run dir only.
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
RUNSB=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1b/runs   # pinned: lane 2 (U3 training jobs)
S=/home/gabriele/fable-upb-staging; KR=$S/regression/kab_realign; U=$S/regression/holdout_u3; N=$S/regression/night; RUNDIR=$1
DEV=${DEVICE:-cuda}; T0=$(date +%s); mkdir -p $RUNDIR
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; exit 0; }
NITEMS=100
if [ -n "${SMOKE:-}" ]; then N=$RUNDIR/night; NITEMS=1; export MAX_FRAMES=40; SPEC="ho=$U/smoke/ho sh=$U/smoke/sh"; MAXI="--max-items 6"
else SPEC="ho=U3-ho-realign800 sh=U3-sh-realign800 ne=U3-ne-realign800"; MAXI=""; fi
mkdir -p $N
for f in $N/U3_probes.json $N/U3_holdout.txt $N/U3_holdout.json; do [ -e $f ] && pf "output_exists $f"; done
for f in KR1_probes.json KR4_probes.json; do [ -s $S/regression/night/$f ] || pf "missing $f"; done
ENC=""; IF=""; SKIP=""
for spec in $SPEC; do n=${spec%%=*}; v=${spec#*=}
  if [ -d "$v" ]; then d=$v; else d=$({ ls -d $RUNSB/$v-2* 2>/dev/null || true; } | sort | tail -1); fi
  ok=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('status'))" "$d/results.json" 2>/dev/null)
  if [ -n "$d" ] && [ -f "$d/cpe_checkpoint.safetensors" ] && [ "$ok" = COMPLETE ]; then ENC="$ENC $n=$d"; IF="$IF,$n"; else SKIP="$SKIP $n"; echo "SKIPPED encoder $n ($v: status $ok)"; fi; done
[ -n "$ENC" ] || pf "no U3 encoder available"
export ENCODERS="$ENC" IFACES="kab=${IF#,}" OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
echo "encoders:$ENC ifaces: $IFACES skipped:$SKIP"
MAX_FRAMES=40 timeout 900 $PY $KR/kab_access.py $RUNDIR/preflight $DEV 1 > $RUNDIR/preflight.log 2>&1 || pf generation
grep -q "^DONE" $RUNDIR/preflight.log || pf generation_incomplete
echo PREFLIGHT_OK
T1=$(date +%s)
$PY $KR/kab_access.py $RUNDIR/gen $DEV $NITEMS > $RUNDIR/gen.log 2>&1; GRC=$?; tail -2 $RUNDIR/gen.log
T2=$(date +%s)
if [ $GRC -ne 0 ] || [ ! -s $RUNDIR/gen/results.json ]; then
  python3 -c "import json;json.dump({'status':'INCONCLUSIVE','note':'generation failed rc $GRC','gpu_wall_s':$T2-$T0},open('$RUNDIR/results.json','w'),indent=1)"; exit 0; fi
timeout 10800 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $RUNDIR/gen/results.json $N/U3_probes.json --plan $S/run/kab1b/plan.json \
  --manifest $S/run/kab1b/kab_train.jsonl --manifest $S/run/kab1b/kab_eval.jsonl --threads 6 $MAXI > $N/U3_probes.log 2>&1
grep -q KAB_PROBE_SCORE_DONE $N/U3_probes.log || { python3 -c "import json;json.dump({'status':'INCONCLUSIVE','note':'probe scoring incomplete','gpu_wall_s':$T2-$T0},open('$RUNDIR/results.json','w'),indent=1)"; exit 0; }
T3=$(date +%s)
timeout 600 python3 $U/u3_an.py $N/U3_holdout $U/data/audit.json $S/regression/night/KR1_probes.json $S/regression/night/KR4_probes.json $N/U3_probes.json > $RUNDIR/an.log 2>&1
grep -q U3_AN_DONE $RUNDIR/an.log || { python3 -c "import json;json.dump({'status':'INCONCLUSIVE','note':'readout failed','gpu_wall_s':$T2-$T0},open('$RUNDIR/results.json','w'),indent=1)"; exit 0; }
python3 - <<EOF
import json
o = json.load(open("$N/U3_holdout.json"))
json.dump({"status": "COMPLETE", "verdict": o["verdict"], "secondary": o.get("secondary"), "encoders": "$ENC".split(), "skipped": "$SKIP".split(),
           "job_start": $T0, "gen_start": $T1, "gen_end": $T2, "score_end": $T3, "gpu_wall_s": $T2 - $T0,
           "outputs": ["$N/U3_holdout.txt", "$N/U3_holdout.json", "$N/U3_probes.json"]}, open("$RUNDIR/results.json", "w"), indent=1, ensure_ascii=False)
EOF
echo JOB_DONE
