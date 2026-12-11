#!/usr/bin/env bash
# Head-silenced trajectory dumps of ONE checkpoint for the EOS head refit (GPU, inference only): the Kabyle evaluation
# rows and the preservation panel of the parents' languages, raw weights, the selected guidance value, seed 11, true
# language id. The head is silenced (threshold 1e9), so every item runs to the frame cap and the states after the
# true end exist. Not a readout: each directory holds EOS_DUMP.json and no standard result. Written 2026-12-11 off
# the worker; NOT YET RUN. The items are the standard panels: fit, offline replay and free-running confirmation are
# separated afterwards BY SPEAKER (eos_fit_adapter.split_of), so the confirmation reads speakers the fit never saw.
# PER_LANGUAGE defaults to 60 (the evaluator takes what the panel holds): a per-language early-stop limit needs
# about 20 replay items per language, with fewer the language is INCONCLUSIVE, not passed.
# usage: run_eos_dump.sh OUT CHECKPOINT [N_KAB=200] [PER_LANGUAGE=60]
set -euo pipefail
OUT=${1:?}; CKPT=${2:?}; NKAB=${3:-200}; NPER=${4:-60}
STAGE=/home/gabriele/fable-upb-staging
G=$STAGE/gap_cycle_20261211; R9=$STAGE/regression/upb_native_r9; N=$G/experiments/r9/next
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
EVAL=$R9/v2/eval_upb_native.py
CPE=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
CFG=$(python3 -c "import json,sys; print(float(json.load(open(sys.argv[1]))['cfg']))" "$R9/runs/W1_SELECTION.json")
test -s "$CKPT"; test ! -e "$OUT"; mkdir -p "$OUT"
BEFORE=$(sha256sum "$CKPT" | cut -d' ' -f1)
sha256sum "$EVAL" "$N/eos_dump.py" "$N/run_eos_dump.sh" "$CKPT" "$R9/panels/acq/kab_eval.jsonl" "$R9/panels/panel_test8.jsonl" > "$OUT/source_hashes.sha256"
dump() { local name=$1 man=$2; shift 2
  "$PY" "$N/eos_dump.py" "$EVAL" --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" --cpe-root "$CPE" --pocket-root "$REMOTE/upb-pocket-tts" \
    --phoneme-root "$REMOTE/upb-remote" --manifest "$man" --out "$OUT/$name" --seed 11 --cfg "$CFG" --lang-mode true --unknown-language null \
    --min-seconds 0 --max-seconds 30 --eos-threshold 1000000000 "$@" > "$OUT/$name.log" 2>&1; }
rc1=0; rc2=0
dump kab "$R9/panels/acq/kab_eval.jsonl" --languages kab --per-language "$NKAB" || rc1=$?
dump preserve "$R9/panels/panel_test8.jsonl" --per-language "$NPER" || rc2=$?
python3 - "$OUT" "$rc1" "$rc2" "$BEFORE" "$(sha256sum "$CKPT" | cut -d' ' -f1)" <<'PY'
import json, os, sys
out, rc1, rc2, before, after = sys.argv[1:6]
parts = {n: (json.load(open(f"{out}/{n}/eos_dump.json")) if os.path.exists(f"{out}/{n}/eos_dump.json") else {"status": "MISSING"}) for n in ("kab", "preserve")}
ok = rc1 == "0" and rc2 == "0" and all(p.get("status") == "COMPLETE" and (p.get("trajectories") or 0) > 0 for p in parts.values()) and before == after
res = {"schema": "upb-eos-dumps/1", "status": "COMPLETE" if ok else "FAILED", "rc": [rc1, rc2], "checkpoint_unchanged": before == after,
       "parts": {n: {"status": p.get("status"), "trajectories": p.get("trajectories")} for n, p in parts.items()}}
with open(f"{out}/eos_dump.json.tmp", "w") as f:
    json.dump(res, f, indent=1); f.flush(); os.fsync(f.fileno())
os.replace(f"{out}/eos_dump.json.tmp", f"{out}/eos_dump.json")
print(json.dumps(res)); sys.exit(0 if ok else 4)
PY
