#!/usr/bin/env bash
# Operational smoke of the SSL-alignment trainer: 40 steps on 96 rows, aligned and time-shuffled; checks the
# alignment gate, that the alignment loss falls only in the aligned arm, and that the fail-closed evaluator
# reads the checkpoint (extra `repa_proj.*` tensors outside the backbone). No model conclusion.
# usage: run_repa_smoke.sh OUT
set -euo pipefail
OUT=${1:?}
V2=/home/gabriele/fable-upb-staging/regression/upb_native_r9/v2
OPTS="--batch-size 8 --flow-batch-multiplier 1 --lr-backbone 1e-5 --lr-encoder 5e-4 --lr-min-ratio 1 --weight-decay 0 --steps 40 --save-every 40 --eval-every 40 --max-train-rows 96 --warmup 5 --seed 20261205 --recipe repa_smoke"
bash "$V2/run_train_repa.sh" "$OUT/aligned" flat_v2 $OPTS > "$OUT.aligned.log" 2>&1 || { tail -5 "$OUT.aligned.log" >&2; }
bash "$V2/run_train_repa.sh" "$OUT/shuffled" flat_v2 $OPTS --repa-shuffle > "$OUT.shuffled.log" 2>&1 || { tail -5 "$OUT.shuffled.log" >&2; }
if [[ -s "$OUT/aligned/train/checkpoint_000040.pt" ]]; then
  bash "$V2/run_eval.sh" "$OUT/aligned/eval" "$OUT/aligned/train/checkpoint_000040.pt" \
    /home/gabriele/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl --per-language 1 --seed 11 --cfg 2.0 \
    --unknown-language null --expect-step 40 > "$OUT.eval.log" 2>&1 || true
fi
python3 - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
def load(p):
    try: return json.load(open(p))
    except Exception: return None
def tele(arm):
    p = f"{out}/{arm}/train/repa_telemetry.jsonl"
    if not os.path.exists(p): return None
    rows = [json.loads(x) for x in open(p)]
    return {"first": sum(r["repa"] for r in rows[:3]) / 3, "last": rows[-1]["repa"], "n": len(rows)} if len(rows) >= 4 else None
gate = load(f"{out}/aligned/train/repa_alignment.json")
a, s = tele("aligned"), tele("shuffled")
gen = load(f"{out}/aligned/eval/gen/results.json") or {}
checks = (gen.get("contract") or {}).get("checks")
ok = bool(gate and gate["passed"] and a and s and a["last"] < a["first"] - 0.02 and a["last"] < s["last"]
          and gen.get("status") == "COMPLETE" and all(v == "PASS" for v in checks.values()))
r = {"status": "SMOKE_OK" if ok else "SMOKE_FAILED", "alignment": gate, "aligned": a, "shuffled": s, "eval_checks": checks,
     "non_backbone_prefixes": ((gen.get("contract") or {}).get("backbone") or {}).get("non_backbone_prefixes")}
json.dump(r, open(f"{out}/results.json", "w"), indent=1); print(json.dumps(r, indent=1))
PY
