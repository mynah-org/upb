#!/usr/bin/env bash
# One intervention read on a whole panel (inference only): generation through the launcher (intervene.py) with the
# inference contract of acq/xz/run_xz_eval.sh, then the calibrated probes with the per-token export. Written
# 2026-12-11 off the worker; NOT YET RUN. Nothing here has a standard name: the directory holds INTERVENED.json, the
# evaluator's result under results.intervened.json, the scoring under *.intervened.* and the verdict in iv_panel.json,
# so no table of standard readouts can pick it up.
# Reading rule (ledger NFR-14): the scorer still expects the MANIFEST's symbol at each position. The rate it prints is
# "judged marked at the expected position" under the intervention, to be read with the unread rate and, once the
# identity rule is calibrated, with the identity cells. usage: run_iv_panel.sh SPEC.json OUT CHECKPOINT PANEL LABEL
set -euo pipefail
SPEC=${1:?}; OUT=${2:?}; CKPT=${3:?}; PAN=${4:?}; LABEL=${5:?}
STAGE=/home/gabriele/fable-upb-staging
G=$STAGE/gap_cycle_20261211; R9=$STAGE/regression/upb_native_r9; N=$G/experiments/r9/next
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
EVAL=$R9/v2/eval_upb_native.py
CPE=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
CFG=$(python3 -c "import json,sys; print(float(json.load(open(sys.argv[1]))['cfg']))" "$R9/runs/W1_SELECTION.json")
COND="upb_true_cfg$(python3 -c "print(f'{float($CFG):g}')")"
test -s "$SPEC"; test -s "$CKPT"; test -s "$PAN"; test ! -e "$OUT"; mkdir -p "$OUT"
sha256sum "$SPEC" "$PAN" "$EVAL" "$N/intervene.py" "$N/run_iv_panel.sh" "$STAGE/regression/kab_acq/kab_probe_score.py" "$CKPT" > "$OUT/source_hashes.sha256"
rc=0
"$PY" "$N/intervene.py" "$SPEC" "$EVAL" --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" --cpe-root "$CPE" \
  --pocket-root "$REMOTE/upb-pocket-tts" --phoneme-root "$REMOTE/upb-remote" --manifest "$PAN" --out "$OUT/kab" \
  --seed 11 --cfg "$CFG" --lang-mode true --unknown-language null --min-seconds 0 --max-seconds 30 --languages kab --per-language 100000 > "$OUT/intervene.log" 2>&1 || rc=$?
src=0
if [[ $rc == 0 && -s "$OUT/kab/results.intervened.json" ]]; then
  python3 "$R9/acq/acq_convert.py" kab "$OUT/kab/results.intervened.json" "$OUT/kab/probe_input.intervened.json" "$LABEL" "$COND" || src=$?
  if [[ $src == 0 ]]; then
    timeout 5400 "$STAGE/cpu.sh" "$STAGE/regression/kab_acq/kab_probe_score.py" "$OUT/kab/probe_input.intervened.json" "$OUT/kab_probe.intervened.json" \
      --manifest "$STAGE/run/kab1b/kab_train.jsonl" --manifest "$STAGE/run/kab1b/kab_eval.jsonl" --tokens-out "$OUT/kab_tokens.intervened.jsonl" > "$OUT/kab_probe.log" 2>&1 || src=$?
  fi
fi
python3 - "$OUT" "$LABEL" "$rc" "$src" "$PAN" "$CKPT" "$(grep -F "  $CKPT" "$OUT/source_hashes.sha256" | cut -d' ' -f1)" <<'PY'
import json, os, sys
out, label, rc, src, pan, ckpt, cksha = sys.argv[1:8]
rows = sum(1 for x in open(pan, encoding="utf-8") if x.strip())
def read(p, default):
    try:
        return json.load(open(p))
    except (OSError, ValueError):                 # absent or cut short: the verdict below is still written
        return default
iv = read(f"{out}/kab/intervention.json", {})
gen = read(f"{out}/kab/results.intervened.json", {"records": []})
n = len({r["filename"] for r in gen["records"]})
same_rows = {r["filename"] for r in gen["records"]} == {json.loads(x)["filename"] for x in open(pan, encoding="utf-8") if x.strip()}   # THIS panel's rows, not only as many
touched = bool(iv.get("null")) or bool(iv.get("tokens_selected_unique_texts")) or bool(iv.get("texts_with_patched_positions"))   # a non-null specification that touched nothing is not a result
tok = f"{out}/kab_tokens.intervened.jsonl"
ok = rc == "0" and src == "0" and iv.get("status") == "COMPLETE" and n == rows == len(gen["records"]) and same_rows and touched and os.path.exists(tok) and os.path.getsize(tok) > 0
res = {"schema": "upb-iv-panel/1", "status": "COMPLETE" if ok else "FAILED", "label": label, "launcher_rc": rc, "scorer_rc": src, "panel_rows": rows, "generated_items": n,
       "checkpoint": ckpt, "checkpoint_sha256": cksha, "weights": "raw (the evaluator's default)", "touched_a_token": touched,
       "specification_sha256": iv.get("specification_sha256"), "null": iv.get("null"), "tokens_selected_unique_texts": iv.get("tokens_selected_unique_texts"),
       "reading": "judged marked at the expected position UNDER the intervention; not a standard readout"}
with open(f"{out}/iv_panel.json.tmp", "w") as f:
    json.dump(res, f, indent=1); f.flush(); os.fsync(f.fileno())
os.replace(f"{out}/iv_panel.json.tmp", f"{out}/iv_panel.json")
print(json.dumps(res)); sys.exit(0 if ok else 4)
PY
