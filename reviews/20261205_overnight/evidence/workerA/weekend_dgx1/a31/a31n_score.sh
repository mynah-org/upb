#!/bin/bash
# A31N CPU scoring (system d = seed-matched neutral) + a31_vs_neutral.py (A31R identity/pool vs this neutral). usage: a31f_score.sh EVAL_RUNDIR OUT_PREFIX
set +e
RD=$1; OUTP=$2
S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend_dgx1/a10; CB=$W/u7code_from_B; C=$S/cpu.sh
[ -e $OUTP.json ] && { echo "output exists $OUTP.json"; exit 1; }
( timeout 9000 $C $CB/u7_score_inlang.py $CB/u7s2_items.json $RD/gen_s2/results.json $RD/s2 --roles kab2_q,kab2_kctx,kab2_k > $RD/score_s2.log 2>&1 ) &
( timeout 9000 $C $S/regression/reuse_h1/h1_score.py $S/regression/u7_redundancy/items_u7.json $RD/gen_h11/results.json $RD/panel_s11.json > $RD/score_h11.log 2>&1 ) &
( timeout 9000 $C $S/regression/reuse_h1/h1_score.py $S/regression/u7_redundancy/items_u7.json $RD/gen_h12/results.json $RD/panel_s12.json > $RD/score_h12.log 2>&1 ) &
wait
grep -q U7_INLANG_SCORE_DONE $RD/score_s2.log && grep -q H1_SCORE_DONE $RD/score_h11.log && grep -q H1_SCORE_DONE $RD/score_h12.log || { echo "SCORING_INCOMPLETE"; exit 1; }
A2=$(ls -d /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/A31R-eval-2* | tail -1)
timeout 3600 $C $S/regression/weekend_dgx1/a31/a31_vs_neutral.py $A2 $OUTP $RD > $RD/readout.log 2>&1 && echo A31N_SCORE_DONE || echo READOUT_FAILED
