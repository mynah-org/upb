#!/bin/bash
# KR5R (weekend_dgx1/enc/PREREG_KR5R.md) = jobs/kr_preserve.sh with outputs KR5R_preserve and PAIRINGS from env; KR5: preservation of the 23 original languages, CLEAN conditioning (data/eval_clean/clean), pairings base+table,
# base+upb (released), base+realign, kab+realign, kab+table; generation + recogniser on the GPU job, then the CPU readout
# (seconds) -> regression/night/KR5R_preserve.{txt,json}. $1 run dir, then NAME=QUEUE_ID or NAME=/abs/encoder/dir.
# env N_OTHER (rows per non-calibrated language, default 12). SMOKE=1: DEVICE=cpu, 1 row of each calibrated language only,
# 40 frames, outputs under the run dir.
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs   # pinned: two lanes are active on this host
S=/home/gabriele/fable-upb-staging; KR=$S/regression/kab_realign; N=$S/regression/night; RUNDIR=$1; shift
DEV=${DEVICE:-cuda}; T0=$(date +%s); mkdir -p $RUNDIR; NO=${N_OTHER:-12}; NC=1000
[ -n "${SMOKE:-}" ] && { N=$RUNDIR/night; NO=0; NC=1; export MAX_FRAMES=40; }
mkdir -p $N
ENC=""
for spec in "$@"; do n=${spec%%=*}; v=${spec#*=}; if [ -d "$v" ]; then d=$v; else d=$(latest $v); fi
  if [ -n "$d" ] && [ -f "$d/cpe_checkpoint.safetensors" ]; then ENC="$ENC $n=$d"; else echo "SKIPPED encoder $n ($v)"; fi; done
export ENCODERS="$ENC" OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
echo "encoders:$ENC"
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; exit 0; }
[ -z "${SMOKE:-}" ] && for f in $N/KR5R_preserve.txt $N/KR5R_preserve.json; do [ -e $f ] && pf "output_exists_$f"; done
MAX_FRAMES=40 timeout 900 $PY $KR/kab_preserve.py $RUNDIR/preflight $DEV 0 1 > $RUNDIR/preflight.log 2>&1 || pf generation
grep -q "^DONE" $RUNDIR/preflight.log || pf generation_incomplete
timeout 300 $PY $KR/kab_preserve_an.py $RUNDIR/preflight/results.json $RUNDIR/preflight/an >> $RUNDIR/preflight.log 2>&1 || pf analysis
echo PREFLIGHT_OK
T1=$(date +%s)
$PY $KR/kab_preserve.py $RUNDIR/gen $DEV $NO $NC > $RUNDIR/gen.log 2>&1; GRC=$?; tail -2 $RUNDIR/gen.log
T2=$(date +%s)
CUDA_VISIBLE_DEVICES="" timeout 900 $PY $KR/kab_preserve_an.py $RUNDIR/gen/results.json $N/KR5R_preserve > $RUNDIR/an.log 2>&1; ARC=$?; tail -8 $RUNDIR/an.log
T3=$(date +%s)
python3 - <<EOF
import json, os
v = json.load(open("$N/KR5R_preserve.json"))["verdicts"] if os.path.isfile("$N/KR5R_preserve.json") else None
json.dump({"status": "COMPLETE" if $GRC == 0 and $ARC == 0 else "INCONCLUSIVE", "gen_rc": $GRC, "analysis_rc": $ARC, "encoders": "$ENC".split(), "verdicts": v,
           "job_start": $T0, "gen_start": $T1, "gen_end": $T2, "job_end": $T3, "gpu_wall_s": $T3 - $T0,
           "outputs": ["$N/KR5R_preserve.txt", "$N/KR5R_preserve.json"]}, open("$RUNDIR/results.json", "w"), indent=1)
EOF
