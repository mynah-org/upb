#!/usr/bin/env bash
# One-command CPU preflight. No GPU is used, no training happens.
#
#   MODEL_DIR=... POCKET_ROOT=... ./bin/preflight_cpu.sh [logdir]
#
# With MODEL_DIR/POCKET_ROOT unset it runs the pure tests and the contract audit
# only; with them set it also runs the 9 real-model checks and the two
# zero-training experiments plus a 2-step training dry run on a synthetic
# plumbing fixture (tones: plumbing evidence only, never a scientific result).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="${1:-$HERE/runs/preflight_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG"
cd "$HERE"
echo "preflight log: $LOG"

echo "== pure tests"
python3 -m pytest tests -q 2>&1 | tee "$LOG/pytest_pure.txt"

if [[ -z "${MODEL_DIR:-}" || -z "${POCKET_ROOT:-}" ]]; then
  echo "MODEL_DIR/POCKET_ROOT not set: stopping after the pure tests"
  exit 0
fi

echo "== real-model checks"
UPB_MODEL_DIR="$MODEL_DIR" UPB_POCKET_ROOT="$POCKET_ROOT" \
  python3 -m pytest tests/test_real_model.py -q -s 2>&1 | tee "$LOG/pytest_real_model.txt"

echo "== contract audit (illustrative inventory)"
python3 bin/audit_contract.py --tokenizer "$MODEL_DIR/tokenizer.json" --n-bins "${N_BINS:-4006}" \
  --sample --out "$LOG/contract_audit_sample.json" 2>&1 | tee "$LOG/contract_audit.txt"

echo "== plumbing fixture"
python3 bin/make_plumbing_fixture.py --out "$LOG/fixture" --speakers 4 --per-speaker 4 2>&1 | tee "$LOG/fixture.txt"

echo "== 2-step training dry run (synthetic fixture, CPU)"
python3 pkgA_interface/train_interface.py \
  --model-dir "$MODEL_DIR" --pocket-root "$POCKET_ROOT" \
  --train-manifest "$LOG/fixture/train.jsonl" --dev-manifest "$LOG/fixture/dev.jsonl" \
  --out "$LOG/A_dry" --arm seg_seq_all --device cpu --dry-run 2>&1 | tee "$LOG/A_dry.txt"

echo "== rekey gap (synthetic fixture, CPU, 4 rows)"
python3 pkgB_rekey/rekey_gap.py \
  --model-dir "$MODEL_DIR" --pocket-root "$POCKET_ROOT" \
  --manifest "$LOG/fixture/dev.jsonl" --vocab-manifest "$LOG/fixture/train.jsonl" \
  --out "$LOG/B1_dry" --rows 4 --batch-size 4 --device cpu --bootstrap 200 2>&1 | tee "$LOG/B1_dry.txt"

echo "preflight done: $LOG"
