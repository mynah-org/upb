#!/bin/bash
# A20H CPU scoring: kab_probe_score.py (unchanged, --tokens-out) on the new generation (3 shards), then a20h_an.py with the A20 seed-11
# rescore tokens (a20_rescore/, produced on CPU before training). usage: a20h_score.sh EVAL_RUNDIR OUT_PREFIX
set +e
RD=$1; OUTP=$2; S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend2_dgx1/a20h
[ -e $OUTP.json ] && { echo "output exists $OUTP.json"; exit 1; }
grep -q RESCORE_DONE $W/a20_rescore/run.log || { echo "A20 rescore not done"; exit 1; }
python3 -c "
import json; r=json.load(open(\"$RD/gen/results.json\")); fs=sorted({x[\"filename\"] for x in r[\"references\"]})
for k in range(3): open(\"$RD/shard%d.txt\" % k, \"w\").write(\"\n\".join(fs[k::3]))"
for k in 0 1 2; do
  timeout 14400 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $RD/gen/results.json $RD/probes_$k.json --plan $S/run/kab1b/plan.json \
    --manifest $S/run/kab1b/kab_train.jsonl --manifest $S/run/kab1b/kab_eval.jsonl --threads 5 --filter $RD/shard$k.txt --tokens-out $RD/tokens_$k.jsonl > $RD/probes_$k.log 2>&1 &
done
wait
for k in 0 1 2; do grep -q KAB_PROBE_SCORE_DONE $RD/probes_$k.log || { echo "PROBE_SCORING_INCOMPLETE shard $k"; exit 1; }; done
timeout 1800 $S/cpu.sh $W/a20h_an.py $S/regression/weekend2_dgx1/a20p/census.json $OUTP $RD/gen/results.json $RD/tokens_0.jsonl $RD/tokens_1.jsonl $RD/tokens_2.jsonl \
  $W/a20_rescore/tokens_0.jsonl $W/a20_rescore/tokens_1.jsonl --legacy-gen $W/a20_rescore/results.json > $RD/an.log 2>&1
grep -q A20H_AN_DONE $RD/an.log && echo A20H_SCORE_DONE || echo READOUT_FAILED
