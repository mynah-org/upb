#!/bin/sh
# Per-arm ka readout + paired bootstrap (DGX1, CPU via cpu.sh).
# Usage: run_ka_arm.sh <arm_out_subdir> <tag> <ctrl_tag|NONE>
#   arm_out_subdir: e.g. fs0d1000 under ~/upb-runtime/exp/nc1/KAEGbig/
#   Writes staging-ka1/readout_big_<tag>.json (+ _pertoken.jsonl dump).
#   If ctrl_tag != NONE, also runs bootstrap ctrl vs arm ->
#   staging-ka1/bootstrap_<ctrl>_vs_<tag>.json (reps 10000, seed 23,
#   measurer staging-ka1/measurer_domain_v2.json).
set -eu
ARM=$1; TAG=$2; CTRL=${3:-NONE}
export UPB_STAGE=$HOME/fable-upb-staging
G=$HOME/upb-runtime/exp/nc1/KA-GATE
EV=$HOME/upb-runtime/exp/nc1/KAEGbig/$ARM
OUT=$HOME/upb-runtime/staging-ka1/readout_big_$TAG.json
$UPB_STAGE/cpu.sh $HOME/upb/reviews/20261226_night/ka_readout2.py \
  $G/probe_tokens_rthull_v1.jsonl $G/probe_tokens_v1.jsonl \
  $G/tts_tokens_pt_v1.jsonl $EV $OUT
if [ "$CTRL" != "NONE" ]; then
  CTRL_DUMP=$HOME/upb-runtime/staging-ka1/readout_big_${CTRL}_pertoken.jsonl
  ARM_DUMP=${OUT%.json}_pertoken.jsonl
  $UPB_STAGE/cpu.sh $HOME/upb/reviews/20261226_night/ka_paired_bootstrap.py \
    $CTRL_DUMP $ARM_DUMP \
    --out $HOME/upb-runtime/staging-ka1/bootstrap_${CTRL}_vs_${TAG}.json \
    --reps 10000 --seed 23 \
    --measurer $HOME/upb-runtime/staging-ka1/measurer_domain_v2.json
fi
echo "done $TAG"
