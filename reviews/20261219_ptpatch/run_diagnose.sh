#!/bin/bash
# §58 Stage-0 EOS diagnose on SEQSTEP4AR-S23 (worker dgx2, CPU via cpu.sh steps).
# extract-head -> label -> diagnose. Serial, fail-closed outputs must not exist.
set -u
CPU=~/fable-upb-staging/cpu.sh
REPAIR=~/upb/experiments/prosody/eos_repair.py
CKPT=~/upb-runtime/exp/nc1/SEQSTEP4AR-S23/train/checkpoint_000500.pt
BASE=~/upb-runtime/exp/nc1/EOSDUMP-SEQSTEP4AR-S23
OUT=~/upb-runtime/staging-step4/eosdiag_step4ar
mkdir -p "$OUT"
cd ~/upb || exit 9

if [ ! -f "$OUT/head_orig.pt" ]; then
  echo "== extract-head =="
  $CPU "$REPAIR" extract-head --checkpoint "$CKPT" --weights ema --out "$OUT/head_orig.pt" || exit 2
fi

DUMPS=""
for r in pv11 pv29 pv47 pt11 pt29 ar11; do
  if [ -f "$BASE/$r/dump_index.jsonl" ]; then DUMPS="$DUMPS $BASE/$r"; else echo "MISSING DUMP $r"; fi
done
echo "dumps:$DUMPS"

if [ ! -f "$OUT/items.jsonl" ]; then
  echo "== label =="
  ARGS=""
  for d in $DUMPS; do ARGS="$ARGS --dump $d"; done
  $CPU "$REPAIR" label $ARGS --out "$OUT/items.jsonl" || exit 3
fi
wc -l "$OUT/items.jsonl"

if [ ! -f "$OUT/diagnose_receipt.json" ]; then
  echo "== diagnose =="
  ARGS=""
  for d in $DUMPS; do ARGS="$ARGS --dump $d"; done
  $CPU "$REPAIR" diagnose $ARGS --items "$OUT/items.jsonl" --head "$OUT/head_orig.pt" \
    --out "$OUT/diagnose_receipt.json"
  echo "DIAGNOSE_EXIT=$? (0=HEALTHY 3=PATHOLOGY)"
fi
ls -la "$OUT"
