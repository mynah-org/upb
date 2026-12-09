#!/bin/bash
# listening pack, worker B part (CPU)
source "$(dirname "$0")/common.sh"; set +e
O=/home/gabriele/fable-upb-staging/run/listening_20261201; LP="/home/gabriele/fable-upb-staging/cpu.sh $X/bin/listening_pack.py --ctc-model-dir $CTC --out $O"
$LP --kind cpe --name R3_heldout_g_4lang --results $(latest R3-cpe-heldout-free-running)/cpe/results.json --models teacher,factorized,shuffled,atomic --role heldout --per-language 3
$LP --kind cpe --name R3_heldout_g_7lang --results $(latest R3c-cpe7-eval-holdout-g-r1)/cpe/results.json --models teacher,factorized7,shuffled7 --role heldout --per-language 2
$LP --kind beja --name Beja_length_and_stopping --results $(latest R1t-beja-eval)/beja/results.json --models base,lora,replay_only --conditions orig,a_short,a_long --per-language 6 --manifest /home/gabriele/fable-upb-staging/run/beja/eval.jsonl
echo PACK_DONE
