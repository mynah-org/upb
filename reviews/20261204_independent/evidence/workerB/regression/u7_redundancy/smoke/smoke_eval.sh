#!/bin/bash
# CPU smoke on worker B of the exact U7 eval job script (all three modes) with the smoke deltas (2-step dry runs),
# 2 items per role, 40 frames. Fake runs dir smoke/runs; outputs smoke/out. Readouts on this tiny set are expected INCONCLUSIVE / NO_GO.
U=/home/gabriele/fable-upb-staging/regression/u7_redundancy; SM=$U/smoke
until grep -q SMOKE_TRAIN_DONE $SM/smoke_train.out; do sleep 30; done
mkdir -p $SM/runs $SM/out
for p in S F; do for a in a b c d; do src=$SM/train_b; [ $a = d ] && src=$SM/train_d
  mkdir -p $SM/runs/U7SMK-$p-train-$a-20261204T000000Z; ln -sfn $src $SM/runs/U7SMK-$p-train-$a-20261204T000000Z/train; done; done
export U7_DEVICE=cpu U7_MAXI=2 U7_RUNS=$SM/runs U7_OUT=$SM/out MAX_FRAMES=40
for m in sentinel inlang panel; do
  R=$SM/runs/U7SMK-F-eval-$m-20261204T000000Z; [ $m = sentinel ] && R=$SM/runs/U7SMK-S-eval-20261204T000000Z
  P=U7SMK-F-train; [ $m = sentinel ] && P=U7SMK-S-train
  mkdir -p $R; nice -n 15 bash $U/u7_eval.sh $R $m $P 2 > $R/process.log 2>&1; echo "$m rc $? $(cat $R/results.json)"
done
echo SMOKE_EVAL_DONE
