#!/bin/bash
# VI-B training arm (worker A). $1 run dir, $2 arm (VD | XS | FZ). K1 recipe exactly (plan run/kab1b, LoRA r16 + table,
# 4000 steps, batch 8, target share .5, seed 20261201, cfg dropout .2, UPB_TRIM_SILENCE=0.10,0.15) through
# regression/voice_inv/train_vi.py (train_r1.py copy + options). Arms:
#   VD  --target-voice-drop 0.5   (target rows: voice dropped with p = 1 - .5 * .8 = .6 in total)
#   XS  --cross-speaker-prompt    (target rows prompted by a different Kabyle speaker)
#   FZ  --lora-layers = complement of regression/night/VI_A_layers.json "frozen_layers" (pre-registered rule; if the file
#       is missing: frozen 0-5, recorded in results.json)
# Pre-registered: regression/voice_inv/PREREG_VI_B_20261204.md. SMOKE=1: CPU dry run with 24/16 rows.
# Optional $3 = training seed (replication, PREREG_VI_B_CC_REP_20261204.md); omitted = the recipe seed 20261201 (unchanged).
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
S=/home/gabriele/fable-upb-staging; V=$S/regression/voice_inv; N=$S/regression/night; RUNDIR=$1; ARM=$2
mkdir -p $RUNDIR; T0=$(date +%s)
export UPB_TRIM_SILENCE=0.10,0.15 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; exit 0; }
case $ARM in
  VD) OPT="--target-voice-drop 0.5";;
  RS) OPT="--two-prompt resample"; STEPS=1500;;
  CC) OPT="--two-prompt consistency --w-consistency 1.0"; STEPS=1500;;
  N15) OPT=""; STEPS=1500;;   # steps-matched neutral control for RS / CC: K1 recipe at 1,500 steps, no prompt resampling, no consistency (PREREG_VI_B_CC_REP A1)
  XS) OPT="--cross-speaker-prompt";;
  FZ) if [ -s $N/VI_A_layers.json ]; then LAY=$(python3 -c "import json;print(','.join(map(str,json.load(open('$N/VI_A_layers.json'))['lora_layers'])))"); SRC=VI_A
      else LAY=$(seq -s, 6 23); SRC=fallback_missing_VI_A; fi
      OPT="--lora-layers $LAY"; echo "FZ lora layers $LAY ($SRC)";;
  *) pf "unknown arm $ARM";;
esac
[ -n "${3:-}" ] && OPT="$OPT --seed $3"
for f in $S/run/kab1b/plan.json $S/run/kab1b/train.jsonl $V/train_vi.py; do [ -s $f ] || pf "missing $f"; done
[ -e $RUNDIR/train/delta_004000.safetensors ] && pf "output exists"
ARGS="--model-dir $M --pocket-root $P --plan $S/run/kab1b/plan.json --train-manifest $S/run/kab1b/train.jsonl --arm lora $OPT"
if [ -n "${SMOKE:-}" ]; then
  timeout 1700 $V/../../cpu.sh $V/train_vi.py $ARGS --dry-run --device cpu --out $RUNDIR/preflight --max-target-rows 24 --max-replay-rows 16 > $RUNDIR/preflight.log 2>&1 || pf dry_run
  grep -q DRY_RUN_OK $RUNDIR/preflight.log || pf dry_run; echo SMOKE_OK; exit 0
fi
timeout 900 $PY $V/train_vi.py $ARGS --dry-run --device cuda --out $RUNDIR/preflight > $RUNDIR/preflight.log 2>&1 || pf dry_run
grep -q DRY_RUN_OK $RUNDIR/preflight.log || pf dry_run
echo PREFLIGHT_OK
$PY $V/train_vi.py $ARGS --steps ${STEPS:-4000} --ckpt-every 500 --log-every 50 --device cuda --out $RUNDIR/train > $RUNDIR/train.log 2>&1; RC=$?
tail -5 $RUNDIR/train.log
T1=$(date +%s)
python3 - <<PYEOF
import json, os
rows = [json.loads(l) for l in open("$RUNDIR/train/progress.jsonl")] if os.path.isfile("$RUNDIR/train/progress.jsonl") else []
tr = [r for r in rows if r.get("kind") == "train"]
ok = $RC == 0 and os.path.isfile("$RUNDIR/train/delta_%06d.safetensors" % ${STEPS:-4000})
json.dump({"status": "COMPLETE" if ok else "INCONCLUSIVE", "arm": "$ARM", "options": "$OPT", "seed": "${3:-20261201}", "rc": $RC,
           "first": tr[0] if tr else None, "last": tr[-1] if tr else None, "steps": tr[-1]["step"] if tr else 0,
           "delta": "$RUNDIR/train/delta_%06d.safetensors" % ${STEPS:-4000} if ok else None, "gpu_wall_s": $T1 - $T0},
          open("$RUNDIR/results.json", "w"), indent=1)
PYEOF
echo JOB_DONE
