#!/bin/bash
# corrected P5b, one arm end to end; $1 run dir, $2 arm name, $3 embedding, $4 analogy, $5 analogy layer, $6 steps
source "$(dirname "$0")/common.sh"
RUN=/home/gabriele/fable-upb-staging/run; ST=$(printf %06d ${6:-2000})
RUNDIR=$1
preflight_failed() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUNDIR/results.json','w'))"; exit 0; }
C=$RUN/contract_p2/interface_contract.json
timeout 900 $PY $X/p5_composition/train_composition.py --model-dir $M --pocket-root $P --contract $C --holdout $RUN/holdout_g.json \
  --train-manifest $D/train.jsonl --dev-manifest $D/dev.jsonl --out $1/preflight/train --arm pf --embedding $3 --analogy $4 --analogy-layer $5 \
  --train-layers 0,1,2,3 --w-null 1.0 --steps 4 --ckpt-every 4 --eval-every 4 --train-limit 80 --dev-limit 8 --min-train-rows 8 --device cuda > $1/preflight.log 2>&1 || preflight_failed train
timeout 900 $PY $X/bin/generate_free_running.py --model-dir $M --pocket-root $P --phoneme-root $R --manifest $D/test.jsonl --contract $C \
  --init-checkpoint $1/preflight/train/step_000000.safetensors --checkpoint $1/preflight/train/step_000004.safetensors --limit 2 --seed 11 \
  --device cuda --out $1/preflight/fr >> $1/preflight.log 2>&1 || preflight_failed generate
echo PREFLIGHT_OK
$PY $X/p5_composition/train_composition.py --model-dir $M --pocket-root $P --contract $RUN/contract_p2/interface_contract.json \
  --holdout $RUN/holdout_g.json --train-manifest $D/train.jsonl --dev-manifest $D/dev.jsonl --out $1/train --arm $2 \
  --embedding $3 --analogy $4 --analogy-layer $5 --train-layers 0,1,2,3 --w-null 1.0 --steps ${6:-2000} --ckpt-every 1000 --eval-every 1000 --device cuda | tail -8
$PY $X/bin/generate_free_running.py --model-dir $M --pocket-root $P --phoneme-root $R --manifest $D/test.jsonl \
  --contract $RUN/contract_p2/interface_contract.json --init-checkpoint $1/train/step_000000.safetensors \
  --checkpoint $1/train/step_$ST.safetensors --limit 120 --seed 11 --seed 12 --device cuda --out $1/fr | tail -12
$PY $X/bin/score_recognition.py --results $1/fr/results.json --ctc-model-dir $CTC --focus ɡ --device cuda --out $1/fr/per.json | tail -3 || [ $? -eq 3 ]
cp $1/fr/per.json $1/results.json
