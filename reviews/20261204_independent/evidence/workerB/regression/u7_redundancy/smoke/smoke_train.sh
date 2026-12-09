#!/bin/bash
# CPU smoke on worker B of the exact U7 training call (arm b and arm d): 2-step dry run with restoration self-test, then a resumed dry run.
source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh
export UPB_TRIM_SILENCE=0.10,0.15
O=$U/smoke
for a in b d; do B=$S/run/u7_$a
$S/cpu.sh $X/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl --arm lora --dry-run --device cpu --max-target-rows 8 --max-replay-rows 8 --out $O/train_$a > $O/train_$a.log 2>&1; echo $a rc1 $?
$S/cpu.sh $X/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl --arm lora --dry-run --device cpu --max-target-rows 8 --max-replay-rows 8 --resume $O/train_$a --out $O/train_${a}_resume > $O/train_${a}_resume.log 2>&1; echo $a rc2 $?
done
echo SMOKE_TRAIN_DONE
