#!/bin/bash
# STIT preflight for a training job (CPU only, read-only on the data). New helper; it does not source common.sh.
# usage: stit_preflight.sh RUN_DIR [OUT_DIR]
#   RUN_DIR holds train.jsonl and (optionally) eval.jsonl and plan.json.
#   Optional env: STIT_RULES (orthography / count rules JSON), STIT_READOUTS (evaluator readouts JSON),
#   STIT_REGISTRY (calibration registry JSON), STIT_FIELD_MAP (default path=audio,transcript=ipa),
#   STIT_SPEAKER_DISJOINT (default *), STIT_LANG_FIELD (default language,lang), STIT_WORKERS (default 4).
# Exit code: 0 PASS / WARNING (readouts without a usable cell are INCONCLUSIVE in advance), 1 hard failure
# (the job must not start), 3 usage error. Report: OUT_DIR/preflight.json and preflight.txt.
set -u
RUN=${1:?usage: stit_preflight.sh RUN_DIR [OUT_DIR]}
RUN=$(cd "$RUN" && pwd)
OUT=${2:-$HOME/fable-upb-staging/regression/stit_integration/preflight/$(basename "$RUN")_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$OUT"
STIT=$HOME/stit-integration/stit_cli.py
[ -f "$RUN/train.jsonl" ] || { echo "stit_preflight: no $RUN/train.jsonl" >&2; exit 3; }
ARGS=(preflight "$RUN/train.jsonl" --field-map "${STIT_FIELD_MAP:-path=audio,transcript=ipa}"
      --lang-field "${STIT_LANG_FIELD:-language,lang}" --speaker-disjoint "${STIT_SPEAKER_DISJOINT:-*}"
      --workers "${STIT_WORKERS:-4}" --out "$OUT/preflight.json")
[ -f "$RUN/eval.jsonl" ] && ARGS+=(--valid "$RUN/eval.jsonl")
[ -f "$RUN/plan.json" ] && ARGS+=(--plan "$RUN/plan.json")
[ -n "${STIT_RULES:-}" ] && ARGS+=(--orthography "$STIT_RULES")
[ -n "${STIT_READOUTS:-}" ] && ARGS+=(--readouts "$STIT_READOUTS")
[ -n "${STIT_REGISTRY:-}" ] && ARGS+=(--registry "$STIT_REGISTRY")
"$HOME/fable-upb-staging/cpu.sh" "$STIT" "${ARGS[@]}" > "$OUT/preflight.txt" 2>&1
RC=$?
tail -25 "$OUT/preflight.txt"
echo "stit_preflight: rc=$RC report=$OUT/preflight.json"
exit $RC
