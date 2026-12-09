#!/bin/bash
# STIT baseline-vs-candidate regression for an evaluation output directory (CPU only). New helper.
# usage: stit_regress.sh EVAL_DIR CANDIDATE_SYSTEM BASELINE_SYSTEM [extra stit regress args...]
#   EVAL_DIR holds a generation manifest gen.jsonl (stit.generation/0) and optionally rec*.jsonl
#   (stit.recognition/0) and obs*.jsonl (stit.observation/0). Optional env: STIT_REGISTRY (calibration registry).
# Writes EVAL_DIR/stit_regress.json and stit_regress.txt next to the evaluation. Exit: 0 PASS / WARN,
# 1 FAIL / INCONCLUSIVE / UNSUPPORTED in a confirmatory gate, 3 usage error.
set -u
D=${1:?usage: stit_regress.sh EVAL_DIR CANDIDATE BASELINE [args]}; C=${2:?candidate}; B=${3:?baseline}; shift 3
[ -f "$D/gen.jsonl" ] || { echo "stit_regress: no $D/gen.jsonl" >&2; exit 3; }
ARGS=(regress "$D/gen.jsonl" --candidate-system "$C" --baseline-system "$B" --out "$D/stit_regress.json")
for f in "$D"/rec*.jsonl; do [ -f "$f" ] && ARGS+=(--recognition "$f"); done
for f in "$D"/obs*.jsonl; do [ -f "$f" ] && ARGS+=(--observations "$f"); done
[ -n "${STIT_REGISTRY:-}" ] && ARGS+=(--registry "$STIT_REGISTRY")
"$HOME/fable-upb-staging/cpu.sh" "$HOME/stit-integration/stit_cli.py" "${ARGS[@]}" "$@" > "$D/stit_regress.txt" 2>&1
RC=$?
grep -E "^sections|^VERDICT" "$D/stit_regress.txt"
echo "stit_regress: rc=$RC report=$D/stit_regress.json"
exit $RC
