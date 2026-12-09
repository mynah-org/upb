#!/bin/bash
# CPU variant of run_job.sh (same steps; one process at a time, cpu.sh = 6 threads, nice 15). $1 = out dir
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
T=/home/gabriele/fable-upb-staging/regression/ta_eos; B=/home/gabriele/fable-upb-staging/run/ta3; G=$1; C=/home/gabriele/fable-upb-staging/cpu.sh
mkdir -p $G; date -u +%FT%TZ > $G/started
$C $T/eos_early_gen.py --model-dir $M --pocket-root $P --phoneme-root $R --plan $B/plan.json --eval-manifest $B/eval.jsonl \
  --items $T/items_short.json --n-bins 4006 --device cpu --out $G > $G/gen.log 2>&1 || { echo GEN_FAILED; exit 1; }
$C $X/bin/score_recognition.py --results $G/results.json --ctc-model-dir $CTC --reference-model base --device cpu --out $G/per.json > $G/score.log 2>&1
$C $T/analyse.py $G $T/verdict > $T/verdict.log 2>&1
$C /home/gabriele/fable-upb-staging/regression/ssl_probe_score.py $G/results.json /home/gabriele/fable-upb-staging/regression/ta_acq/ssl_probe_v2 /home/gabriele/fable-upb-staging/run/ta2/ta_train_used.jsonl $G/probes.json > $G/probes.log 2>&1
$C $T/analyse.py $G $T/verdict > $T/verdict.log 2>&1
date -u +%FT%TZ > $G/finished; echo CHAIN_DONE
