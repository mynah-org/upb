#!/bin/bash
# E4 (lane 2): released UPB-23 seed1 vs clean retrain (E3) [vs overlap-control retrain (E3b) if it completed] vs the
# backbone table, on CLEAN conditioning only, same items and seeds (one eval_cpe_heldout.py run generates all models),
# recogniser scoring as jobs/cpe23_all.sh retention, then regression/enc_cond/e4_analyze.py ->
# regression/night/E4_clean_retrain.{txt,json}. $1 run dir; $2 E3 queue id; $3 E3b queue id.
source /home/gabriele/fable-upb-staging/jobs/common.sh
RUN=$1; E3ID=${2:-E3-enc-clean-retrain}; E3BID=${3:-E3b-enc-ovlctl-retrain}
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
EC=/home/gabriele/fable-upb-staging/regression/enc_cond; DATA=/home/gabriele/fable-upb-staging/data/mls23clean
L2=${L2_RUNS:-$E/worker-runtime/dgx1b/runs}   # lane-2 run dirs (common.sh's latest() looks at the main lane)
OUTP=${OUTP:-/home/gabriele/fable-upb-staging/regression/night/E4_clean_retrain}
preflight_failed() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUN/results.json','w'))"; exit 0; }
ckpt_of() { local d; d=$({ ls -d $L2/$1-2* 2>/dev/null || true; } | sort | tail -1); [ -n "$d" ] && [ -f "$d/results.json" ] || return 0
  python3 -c "import json,os;c=json.load(open('$d/results.json')).get('checkpoint_dir','');print(c if c and os.path.isfile(c+'/cpe_checkpoint.safetensors') else '')"; }
CK=$(ckpt_of $E3ID); [ -n "$CK" ] || preflight_failed no_e3_checkpoint
CKB=$(ckpt_of $E3BID); [ -n "${REQUIRE_OVL:-}" ] && [ -z "$CKB" ] && preflight_failed no_ovlctl_checkpoint
S1=/home/gabriele/fable-upb-staging/checkpoints/20261201/bundles/UPB-23-seed1
for f in $OUTP.txt $OUTP.json; do [ -e $f ] && preflight_failed output_exists; done
ARMS="--arm upb23_seed1=$S1 --arm upb23_clean=$CK"; [ -n "$CKB" ] && ARMS="$ARMS --arm upb23_ovlctl=$CKB" || echo "NO overlap-control checkpoint: arm skipped"
echo "arms: $ARMS"
O=$RUN/gen
$PY $X/p5_composition/eval_cpe_heldout.py --model-dir $M --pocket-root $P --phoneme-root $R --cpe-package $N $ARMS \
  --holdout k --neighbour t --probe --allow-shared-readers \
  --train-manifest /home/gabriele/fable-upb-staging/data/mls23/train.jsonl --eval-manifest $DATA/test.jsonl \
  --max-items ${ITEMS:-184} --seed 11 --seed 12 --n-bins 4006 --device ${DEVICE:-cuda} --out $O | tail -12
DEV=${DEVICE:-cuda}
$PY $X/bin/score_recognition.py --results $O/results.json --ctc-model-dir $CTC --reference-model teacher --device $DEV --out $O/per.json | tail -3 || [ $? -eq 3 ]
$PY $X/bin/reaggregate_recognition.py --per $O/per.json --reference-model teacher --out $O/recognition.json | tail -3
$PY $X/r1_acquisition/preservation.py --results $O/results.json --reference-model teacher --out $O/preservation.json
$PY $EC/e4_analyze.py $O $DATA/test.jsonl $OUTP $RUN/results.json
