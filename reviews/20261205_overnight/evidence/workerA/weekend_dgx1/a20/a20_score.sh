#!/bin/bash
# A20 CPU probe scoring (kab_probe_score.py unchanged) + readout a20_an.py. usage: a20_score.sh EVAL_RUNDIR OUT_PREFIX [MAXI]
set +e
RD=$1; OUTP=$2; MAXI=(); [ -n "${3:-}" ] && MAXI=(--max-items $3)
S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend_dgx1/a20
[ -e $OUTP.json ] && { echo "output exists $OUTP.json"; exit 1; }
timeout 10800 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $RD/gen/results.json $RD/probes.json --plan $S/run/kab1b/plan.json \
  --manifest $S/run/kab1b/kab_train.jsonl --manifest $S/run/kab1b/kab_eval.jsonl --threads 6 "${MAXI[@]}" > $RD/probes.log 2>&1
grep -q KAB_PROBE_SCORE_DONE $RD/probes.log || { echo PROBE_SCORING_INCOMPLETE; exit 1; }
timeout 600 $S/cpu.sh $W/a20_an.py $OUTP $RD > $RD/an.log 2>&1
grep -q A20_AN_DONE $RD/an.log && echo A20_SCORE_DONE || echo READOUT_FAILED
