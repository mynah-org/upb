#!/bin/bash
# §59 Stage-1 EOS diagnose (one checkpoint per invocation, CPU via cpu.sh).
# Usage: run_diagnose_s59.sh CKPT BASE_DUMPS_DIR OUT_DIR
# extract-head -> label -> diagnose. Fail-closed: outputs must not exist.
# Regimes from dump dir names <panel><seed> under BASE (pv11, pt11, ...).
set -u
CPU=~/fable-upb-staging/cpu.sh
REPAIR=~/upb/experiments/prosody/eos_repair.py
CKPT="$1"; BASE="$2"; OUT="$3"
mkdir -p "$OUT"
cd ~/upb || exit 9

if [ ! -f "$OUT/head_orig.pt" ]; then
  echo "== extract-head =="
  $CPU "$REPAIR" extract-head --checkpoint "$CKPT" --weights ema --out "$OUT/head_orig.pt" || exit 2
fi

DUMPS=""
for d in "$BASE"/*/; do
  if [ -f "$d/dump_index.jsonl" ]; then DUMPS="$DUMPS ${d%/}"; else echo "MISSING DUMP $d"; fi
done
echo "dumps:$DUMPS"
[ -n "$DUMPS" ] || exit 4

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
