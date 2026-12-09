#!/bin/bash
# B20-on-A CPU probe scoring (ssl_probe_score.py unchanged, Tamil probes regression/ta_acq/ssl_probe_v2, train manifest = B11's run/ta3
# rows copied from worker B) + readout b20_an.py. usage: b20_score.sh EVAL_RUNDIR OUT_PREFIX
set +e
RD=$1; OUTP=$2; S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend_dgx1/b20
[ -e $OUTP.json ] && { echo "output exists $OUTP.json"; exit 1; }
timeout 10800 $S/cpu.sh $S/regression/ssl_probe_score.py $RD/gen/results.json $S/regression/ta_acq/ssl_probe_v2 $S/weekend/b20/from_B/run_ta3/train.jsonl $RD/probes.json ta > $RD/probes.log 2>&1
RC=$?
[ $RC -eq 0 ] && [ -s $RD/probes.json ] || { echo "PROBE_SCORING_FAILED rc $RC"; exit 1; }
timeout 600 $S/cpu.sh $W/b20_an.py $OUTP $RD > $RD/an.log 2>&1
grep -q B20A_AN_DONE $RD/an.log && echo B20A_SCORE_DONE || echo READOUT_FAILED
