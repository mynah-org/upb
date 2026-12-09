#!/bin/bash
# B20A-mechanism CPU scoring: ssl_probe_score.py (unchanged, PROBE_TOKENS_OUT) on the new arms; readout b20m_an.py with the
# B20A-eval-r token rescore (b20a_rescore/, CPU, done before training). usage: b20m_score.sh EVAL_RUNDIR OUT_PREFIX
set +e
RD=$1; OUTP=$2; S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend2_dgx1/b20m
[ -e "$OUTP.json" ] && { echo "output exists"; exit 1; }
[ -s $W/b20a_rescore/probes.json ] || { echo "B20A rescore not done"; exit 1; }
PROBE_TOKENS_OUT=$RD/ta_tokens.jsonl timeout 14400 $S/cpu.sh $S/regression/ssl_probe_score.py $RD/gen/results.json $S/regression/ta_acq/ssl_probe_v2 \
  $S/weekend/b20/from_B/run_ta3/train.jsonl $RD/probes.json ta > $RD/probes.log 2>&1
[ -s $RD/probes.json ] || { echo PROBE_SCORING_FAILED; exit 1; }
timeout 1800 $S/cpu.sh $W/b20m_an.py $OUTP $W/data/EXPOSURE.json $W/ta_contract.json $W/b20a_rescore/ta_tokens.jsonl $RD/ta_tokens.jsonl > $RD/an.log 2>&1
grep -q B20M_AN_DONE $RD/an.log && echo B20M_SCORE_DONE || echo READOUT_FAILED
