#!/usr/bin/env bash
# Inference-only noise intervention on stopping (see build_noise_plan.py). Same pinned evaluator and recording loop
# as the factorial; the plan composes each condition's per-frame noise from real streams. Resumable.
# usage: run_noise.sh RUN_DIR CHECKPOINT SEEDRUN_DIR PANEL [evaluator options...]
set -euo pipefail
RUN=${1:?}; CKPT=${2:?}; SEEDRUN=${3:?}; PANEL=${4:?}; shift 4
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
ID=$(basename "$RUN" | sed -E 's/-20[0-9]{6}T[0-9]{6}Z$//')
OUT=$R9/runs/EOSNOISE/$ID
test -s "$CKPT"; test -s "$SEEDRUN/recognition_input.json"; test -s "$PANEL"
mkdir -p "$RUN" "$OUT"
# PLAN_DIR: a design prepared beforehand (manifest.jsonl, plan.json, design.log) is copied in instead of built
if [[ ! -s "$OUT/design/plan.json" ]]; then
  if [[ -n "${PLAN_DIR:-}" ]]; then mkdir -p "$OUT/design"; cp "$PLAN_DIR/manifest.jsonl" "$PLAN_DIR/plan.json" "$OUT/design/"; cp "$PLAN_DIR/design.log" "$OUT/design.log"
  else python3 "$R9/eos/build_noise_plan.py" "$SEEDRUN" "$PANEL" "$OUT/design" > "$OUT/design.log"; fi
fi
SEEDS=$(python3 -c "import json,sys; print(json.loads(open(sys.argv[1]).read().strip().splitlines()[-1])['seed_args'])" "$OUT/design.log")
sha256sum "$R9/r3/eval_upb_native.py" "$R9/eos/eos_factorial_gen.py" "$R9/eos/build_noise_plan.py" "$R9/eos/run_noise.sh" \
  "$OUT/design/manifest.jsonl" "$OUT/design/plan.json" "$CKPT" > "$OUT/source_hashes.sha256"
if [[ -s "$OUT/gen/results.json" ]] && grep -q '"status": "COMPLETE"' "$OUT/gen/results.json"; then
  echo "generation already complete in $OUT/gen: reused"
else
  [[ -e "$OUT/gen/results.json" ]] && { echo "a non-complete result exists in $OUT/gen: not overwritten" >&2; exit 3; }
  RESUME=(); [[ -e "$OUT/gen/records.partial.jsonl" ]] && RESUME=(--resume)
  # shellcheck disable=SC2086
  "$PY" "$R9/eos/eos_factorial_gen.py" "$R9/r3/eval_upb_native.py" "$OUT/diag" --noise-plan "$OUT/design/plan.json" \
    --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" \
    --pocket-root "$REMOTE/upb-pocket-tts" --phoneme-root "$REMOTE/upb-remote" \
    --manifest "$OUT/design/manifest.jsonl" --out "$OUT/gen" "${RESUME[@]}" $SEEDS "$@"
fi
"$PY" "$STAGE/regression/upb_native/prepare_recognition_input.py" "$OUT/gen/results.json" "$OUT/recognition_input.json"
python3 - "$OUT" > "$OUT/summary.txt" <<'PY'
import json, sys
out = sys.argv[1]
plan = json.load(open(f"{out}/design/plan.json"))
recs = json.load(open(f"{out}/recognition_input.json"))["records"]
A, B = plan["streams"]["A"], plan["streams"]["B"]
by = {}
for r in recs:
    by.setdefault(r["filename"], {})[r["seed"]] = "cap" if r["hit_max_frames"] else r["frames"]
ids = [c for c in (9001, 9110) if str(c) in plan["conditions"]], [c for c in (9002, 9210) if str(c) in plan["conditions"]]
ident = sum(all(by[f].get(c) == by[f].get(A) for c in ids[0]) and all(by[f].get(c) == by[f].get(B) for c in ids[1]) for f in by)
print(f"identity: {ident}/{len(by)} items reproduce streams {A} and {B} exactly")
group = {f: g for g, fs in plan["items"].items() for f in fs}
cols = [A, B] + sorted(int(k) for k in plan["conditions"])
print("item group " + " ".join(f"{c:>5}" for c in cols))
for f in sorted(by, key=lambda f: (group.get(f, ""), f)):
    print(f"{f[-10:]} {group.get(f, '?'):7} " + " ".join(f"{str(by[f].get(c, '-')):>5}" for c in cols))
PY
n_gen=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['records']))" "$OUT/recognition_input.json")
IDENT=$(head -1 "$OUT/summary.txt")
printf '{"status":"COMPLETE","generation":"%s/gen/results.json","diag":"%s/diag","generations":%s,"summary":"%s/summary.txt","identity":"%s","checkpoint":"%s"}\n' \
  "$OUT" "$OUT" "$n_gen" "$OUT" "$IDENT" "$CKPT" > "$RUN/results.json"
cp "$RUN/results.json" "$OUT/results.json"
