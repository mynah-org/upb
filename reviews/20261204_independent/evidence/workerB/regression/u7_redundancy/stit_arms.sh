#!/bin/bash
# STIT audit of the three U7 arm manifests (CPU). Uses the STIT copy 06ba2d8 (training-contract, coverage-loss, atlas).
export PYTHONPATH=/home/gabriele/fable-upb-staging/regression/ar_donor/stit_06ba2d8/src
C=/home/gabriele/fable-upb-staging/cpu.sh; R=/home/gabriele/fable-upb-staging/run; O=/home/gabriele/fable-upb-staging/regression/u7_redundancy/stit
for a in a b c d; do
  ( $C -m stit.cli training-contract $R/u7_$a/target_only.jsonl --policy backbone --out $O/contract_$a.json --format json --quiet; \
    $C -m stit.cli training-contract $R/u7_$a/target_only.jsonl --policy backbone --format text > $O/contract_$a.txt 2>&1; \
    $C -m stit.cli coverage-loss $R/kab1b/train.jsonl $R/u7_$a/train.jsonl --manifest-only --format text > $O/coverage_loss_vs_K1_$a.txt 2>&1; \
    $C -m stit.cli coverage-loss $R/kab1b/train.jsonl $R/u7_$a/train.jsonl --manifest-only --format json --out $O/coverage_loss_vs_K1_$a.json --quiet; \
    $C -m stit.cli atlas $R/u7_$a/target_only.jsonl --unique --format text > $O/atlas_$a.txt 2>&1; \
    $C -m stit.cli atlas $R/u7_$a/target_only.jsonl --unique --format json --out $O/atlas_$a.json --quiet ) &
done
wait; echo STIT_ARMS_DONE
