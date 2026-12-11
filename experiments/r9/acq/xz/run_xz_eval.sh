#!/usr/bin/env bash
# Held-out-segment readout of ONE checkpoint (inference only): generation of the zˤ panel (acq/xz/build_xz_panel.py,
# 146 Kabyle evaluation rows) with the pinned evaluator and the inference contract of run_acq_eval.sh (seed 11,
# selected guidance, true language id), then the calibrated Kabyle probes with the per-token export. One GPU stage
# (about 11 minutes), then CPU scoring. usage: run_xz_eval.sh OUT CHECKPOINT LABEL [extra evaluator options]
# XZ_PANEL=FILE in the environment selects another panel (2026-12-11: the replacement panel of build_xz_panel2.py, whose
# rows carry explicit independent prompts); the completeness check (one recording per panel row) is the same.
set -euo pipefail
OUT=${1:?}; CKPT=${2:?}; LABEL=${3:?}; shift 3
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9; V2=$R9/v2; ACQ=$R9/acq; PAN=${XZ_PANEL:-$R9/panels/acq_xz/kab_zx.jsonl}
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
CFG=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('cfg', 2.0))" "$R9/runs/W1_SELECTION.json" 2>/dev/null || echo 2.0)
COND="upb_true_cfg$(python3 -c "print(f'{float($CFG):g}')")"
test -s "$CKPT"; test -s "$PAN"; test ! -e "$OUT/results.json"; mkdir -p "$OUT"
sha256sum "$PAN" "$V2/eval_upb_native.py" "$ACQ/xz/run_xz_eval.sh" "$ACQ/xz/xz_run_check.py" "$STAGE/regression/kab_acq/kab_probe_score.py" "$CKPT" > "$OUT/source_hashes.sha256"
CKSHA=$(grep -F "  $CKPT" "$OUT/source_hashes.sha256" | cut -d' ' -f1)
# an existing generation is reused only if it is complete and is THIS panel and THIS checkpoint (review 2026-12-11)
if [[ ! -s "$OUT/kab/results.json" ]] || ! python3 "$ACQ/xz/xz_run_check.py" --generation-only "$OUT" "$PAN" "$CKSHA" > /dev/null; then
  mkdir -p "$R9/runs/_moved_aside"
  [[ -e "$OUT/kab" ]] && mv "$OUT/kab" "$R9/runs/_moved_aside/$(basename "$(dirname "$OUT")").$(basename "$OUT").kab.partial_$(date -u +%Y%m%dT%H%M%SZ)"
  "$PY" "$V2/eval_upb_native.py" --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" \
    --pocket-root "$REMOTE/upb-pocket-tts" --phoneme-root "$REMOTE/upb-remote" --manifest "$PAN" --out "$OUT/kab" \
    --seed 11 --cfg "$CFG" --lang-mode true --unknown-language null --min-seconds 0 --max-seconds 30 --languages kab --per-language 100000 "$@"
fi
python3 "$ACQ/acq_convert.py" kab "$OUT/kab/results.json" "$OUT/kab/probe_input.json" "$LABEL" "$COND"
rc=0
timeout 5400 "$STAGE/cpu.sh" "$STAGE/regression/kab_acq/kab_probe_score.py" "$OUT/kab/probe_input.json" "$OUT/kab_probe.json" \
  --manifest "$STAGE/run/kab1b/kab_train.jsonl" --manifest "$STAGE/run/kab1b/kab_eval.jsonl" --tokens-out "$OUT/kab_tokens.jsonl" > "$OUT/kab_probe.log" 2>&1 || rc=$?
chk=0; python3 "$ACQ/xz/xz_run_check.py" "$OUT" "$PAN" "$CKSHA" > "$OUT/run_check.json" || chk=$?
python3 - "$OUT" "$LABEL" "$rc" "$PAN" "$chk" <<'PY'
import json, os, sys
out, label, rc, pan, chk = sys.argv[1:6]
rows = sum(1 for x in open(pan, encoding="utf-8") if x.strip())
gen = json.load(open(f"{out}/kab/results.json"))
n = len({r["filename"] for r in gen["records"]})
ok = rc == "0" and chk == "0" and n == rows          # chk: acq/xz/xz_run_check.py (identity, exact rows, audio, scoring per row)
res = {"status": "COMPLETE" if ok else "SCORING_FAILED", "label": label, "scorer_rc": rc, "panel_rows": rows, "generated_items": n, "run_check_rc": chk, "run_check": f"{out}/run_check.json",
       "kab_probe": f"{out}/kab_probe.json", "tokens": f"{out}/kab_tokens.jsonl"}
tmp = f"{out}/results.json.tmp"
with open(tmp, "w") as f:
    json.dump(res, f, indent=1); f.flush(); os.fsync(f.fileno())
os.replace(tmp, f"{out}/results.json")
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 4)
PY
