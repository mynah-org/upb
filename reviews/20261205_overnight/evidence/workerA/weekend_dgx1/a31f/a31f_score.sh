#!/bin/bash
# A31F CPU scoring (system d only) + merged readout with the A10-eval outputs. usage: a31f_score.sh EVAL_RUNDIR OUT_PREFIX
set +e
RD=$1; OUTP=$2
S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend_dgx1/a10; CB=$W/u7code_from_B; C=$S/cpu.sh
[ -e $OUTP.json ] && { echo "output exists $OUTP.json"; exit 1; }
( timeout 9000 $C $CB/u7_score_inlang.py $CB/u7s2_items.json $RD/gen_s2/results.json $RD/s2 --roles kab2_q,kab2_kctx,kab2_k > $RD/score_s2.log 2>&1 ) &
( timeout 9000 $C $S/regression/reuse_h1/h1_score.py $S/regression/u7_redundancy/items_u7.json $RD/gen_h11/results.json $RD/panel_s11.json > $RD/score_h11.log 2>&1 ) &
( timeout 9000 $C $S/regression/reuse_h1/h1_score.py $S/regression/u7_redundancy/items_u7.json $RD/gen_h12/results.json $RD/panel_s12.json > $RD/score_h12.log 2>&1 ) &
wait
grep -q U7_INLANG_SCORE_DONE $RD/score_s2.log && grep -q H1_SCORE_DONE $RD/score_h11.log && grep -q H1_SCORE_DONE $RD/score_h12.log || { echo "SCORING_INCOMPLETE"; exit 1; }
timeout 3600 $C $S/regression/weekend_dgx1/a31f/a31f_readout.py $RD $OUTP > $RD/readout.log 2>&1
grep -q A10_READOUT_DONE $RD/readout.log && echo A10_SCORE_DONE || echo READOUT_FAILED
