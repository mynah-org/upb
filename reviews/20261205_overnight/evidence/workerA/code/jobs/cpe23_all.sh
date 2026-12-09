#!/bin/bash
# full-inventory encoder over the 23 languages of the backbone: train, retention probe against the teacher, listening samples.
# $1 run dir, $2 steps, $3 d_enc, $4 seed
source "$(dirname "$0")/common.sh"
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
DATA=/home/gabriele/fable-upb-staging/data/mls23; RUNDIR=$1
preflight_failed() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUNDIR/results.json','w'))"; exit 0; }
ARGS="--arm contextual_factorized --model-dir $M --pocket-root $P --holdout-segments '' --stress-mode attach --d-enc ${3:-256} --lang-dropout 0.4 --distill-layers 4,12 --w-z 1.0 --w-layers 0.5 --w-flow 0.25 --w-eos 0.1 --batch-size 8 --lr-cpe 5e-4 --warmup 100 --max-seconds 20.0 --prompt-seconds 5.0 --seed ${4:-20261201} --eval-seed 424242 --device cuda"
python3 - <<PYEOF
import json,collections
for k,n in (("train",12),("dev",3)):
    c=collections.Counter(); out=[]
    for l in open("$DATA/%s.jsonl"%k):
        r=json.loads(l)
        if c[r["language"]]<n: c[r["language"]]+=1; out.append(l)
    open("$DATA/%s_smoke.jsonl"%k,"w").writelines(out)
PYEOF
eval timeout 1200 $PY $N/bin/train_cpe_distill.py $ARGS --train-manifest $DATA/train_smoke.jsonl --dev-manifest $DATA/dev_smoke.jsonl --steps 4 --dry-run --out $1/preflight > $1/preflight.log 2>&1 || preflight_failed dry_run
echo PREFLIGHT_OK
eval $PY $N/bin/train_cpe_distill.py $ARGS --train-manifest $DATA/train.jsonl --dev-manifest $DATA/dev.jsonl --steps ${2:-6000} --eval-every 500 --out $1/enc | tail -5
[ -f $1/enc/cpe_checkpoint.safetensors ] || { echo TRAINING_FAILED; exit 1; }
cp $1/enc/results.json $1/results.json
set +e
# retention against the teacher on test rows of every language (k / t used only to sample rows and give a focus)
$PY $X/p5_composition/eval_cpe_heldout.py --model-dir $M --pocket-root $P --phoneme-root $R --cpe-package $N --arm upb23=$1/enc \
  --holdout k --neighbour t --probe --allow-shared-readers --train-manifest $DATA/train.jsonl --eval-manifest $DATA/test.jsonl \
  --max-items 184 --seed 11 --seed 12 --n-bins 4006 --device cuda --out $1/retention | tail -12
score $1/retention teacher
# listening samples: prototype sentences + two corpus sentences per language
$PY $X/upb_prototype/upb_tts.py --model-dir $M --pocket-root $P --phoneme-root $R --cpe-package $N --cpe $1/enc \
  --sentences $X/upb_prototype/sentences_v1.jsonl --voice-dir /home/gabriele/frankenstein-lab/phon/voices --device cuda --out $1/samples_sentences | tail -2
$PY $X/upb_prototype/upb_tts.py --model-dir $M --pocket-root $P --phoneme-root $R --cpe-package $N --cpe $1/enc \
  --sentences $DATA/sentences_23.jsonl --device cuda --out $1/samples_corpus | tail -2
echo ALL_DONE
