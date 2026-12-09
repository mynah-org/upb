#!/bin/bash
# VI-B evaluation of one backbone on the TABLE path (worker A). $1 run dir, $2 label, $3 delta spec:
#   none | /abs/delta.safetensors | TRAIN:<queue id>  (latest run dir of that id under either lane's runs; its results.json delta)
# env VI_PARTS (default h1kv,access,preserve). GPU generation (vib_gen.py), then CPU scoring inline:
#   h1kv  -> reuse_h1/h1_score.py (unchanged)            -> regression/voice_inv/out/<label>/h1kv_scores.json
#   access-> kab_acq/kab_probe_score.py (unchanged)      -> regression/voice_inv/out/<label>/access_probes.json
#   preserve records                                      -> regression/voice_inv/out/<label>/preserve_results.json
# Pre-registered: regression/voice_inv/PREREG_VI_B_20261204.md. SMOKE=1: CPU, 1 text/item each, 40 frames, outputs in the run dir.
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
S=/home/gabriele/fable-upb-staging; V=$S/regression/voice_inv; RUNDIR=$1; LABEL=$2; DSPEC=$3
DEV=${DEVICE:-cuda}; mkdir -p $RUNDIR; T0=$(date +%s); export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
OUTD=$V/out/$LABEL
[ -n "${SMOKE:-}" ] && { OUTD=$RUNDIR/out/$LABEL; export MAX_FRAMES=40 VI_MAXT=1; }
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; exit 0; }
case $DSPEC in
  none) DELTA=none;;
  TRAIN:*) ID=${DSPEC#TRAIN:}; TD=$(ls -d $E/worker-runtime/dgx1/runs/$ID-2* $E/worker-runtime/dgx1b/runs/$ID-2* 2>/dev/null | sort | tail -1)
           DELTA=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('delta') or '')" $TD/results.json 2>/dev/null);;
  *) DELTA=$DSPEC;;
esac
# optional encoder path (PREREG_VI_B_CC_REP_20261204.md): env VI_ENCODER = encoder dir | RUN:<queue id> (latest COMPLETE
# run dir of that id under either lane, holding cpe_checkpoint.safetensors); unset = table path (unchanged)
if [ -n "${VI_ENCODER:-}" ]; then
  case $VI_ENCODER in
    RUN:*) EID=${VI_ENCODER#RUN:}; VI_ENCODER=$(ls -d $E/worker-runtime/dgx1/runs/$EID-2* $E/worker-runtime/dgx1b/runs/$EID-2* 2>/dev/null | sort | tail -1);;
  esac
  [ -s "$VI_ENCODER/cpe_checkpoint.safetensors" ] && [ -s "$VI_ENCODER/cpe_config.json" ] || pf "encoder missing ($VI_ENCODER)"
  [ -f "$VI_ENCODER/results.json" ] && { python3 -c "import json,sys;sys.exit(0 if json.load(open(sys.argv[1])).get('status') in ('COMPLETE',None) else 1)" $VI_ENCODER/results.json || pf "encoder run not COMPLETE ($VI_ENCODER)"; }
  export VI_ENCODER
fi
echo "label $LABEL delta $DELTA encoder ${VI_ENCODER:-none (table path)}"
[ "$DELTA" = none ] || [ -s "$DELTA" ] || pf "delta missing ($DSPEC -> $DELTA)"
[ -e $OUTD ] && pf "output_exists $OUTD"
mkdir -p $OUTD
PARTS=${VI_PARTS:-h1kv,access,preserve}; export VI_PARTS=$PARTS
if [ -z "${SMOKE:-}" ]; then
  MAX_FRAMES=40 VI_MAXT=1 timeout 900 $PY $V/vib_gen.py $RUNDIR/preflight $DEV $LABEL $DELTA > $RUNDIR/preflight.log 2>&1 || pf generation
  grep -q "^DONE" $RUNDIR/preflight.log || pf generation_incomplete
  echo PREFLIGHT_OK
fi
T1=$(date +%s)
$PY $V/vib_gen.py $RUNDIR/gen $DEV $LABEL $DELTA > $RUNDIR/gen.log 2>&1; GRC=$?; tail -3 $RUNDIR/gen.log
T2=$(date +%s)
grep -q "^DONE" $RUNDIR/gen.log || { python3 -c "import json;json.dump({'status':'INCONCLUSIVE','note':'generation failed rc $GRC','gpu_wall_s':$T2-$T0},open('$RUNDIR/results.json','w'),indent=1)"; exit 0; }
SC=OK
if [[ $PARTS == *h1kv* ]]; then
  timeout 5400 $S/cpu.sh $S/regression/reuse_h1/h1_score.py $S/regression/reuse_h1kv/items_x.json $RUNDIR/gen/h1kv/results.json $OUTD/h1kv_scores.json > $RUNDIR/score_h1kv.log 2>&1
  grep -q H1_SCORE_DONE $RUNDIR/score_h1kv.log || SC=h1kv_scoring_failed
fi
if [[ $PARTS == *access* ]]; then
  timeout 7200 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $RUNDIR/gen/access/results.json $OUTD/access_probes.json --plan $S/run/kab1b/plan.json \
    --manifest $S/run/kab1b/kab_train.jsonl --manifest $S/run/kab1b/kab_eval.jsonl --threads 6 > $RUNDIR/score_access.log 2>&1
  grep -q KAB_PROBE_SCORE_DONE $RUNDIR/score_access.log || SC="$SC access_scoring_failed"
fi
[[ $PARTS == *preserve* ]] && cp $RUNDIR/gen/preserve/results.json $OUTD/preserve_results.json
T3=$(date +%s)
python3 - <<EOF
import json
json.dump({"status": "COMPLETE" if "$SC" == "OK" else "INCONCLUSIVE", "scoring": "$SC", "label": "$LABEL", "delta": "$DELTA", "encoder": "${VI_ENCODER:-}" or None, "parts": "$PARTS",
           "out": "$OUTD", "gen_dir": "$RUNDIR/gen", "job_start": $T0, "gen_start": $T1, "gen_end": $T2, "job_end": $T3, "gpu_wall_s": $T2 - $T0},
          open("$RUNDIR/results.json", "w"), indent=1)
json.dump({"label": "$LABEL", "delta": "$DELTA", "gen_dir": "$RUNDIR/gen", "scoring": "$SC", **({"encoder": "${VI_ENCODER:-}"} if "${VI_ENCODER:-}" else {})}, open("$OUTD/source.json", "w"), indent=1)
EOF
echo JOB_DONE
