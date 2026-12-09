#!/usr/bin/env bash
# Encoder analogy diagnostic (CPU) over every wave-2 run present on this worker: initial and last checkpoint,
# raw and EMA weights; held-out arms are flagged with their phone (W2H = ɡ, W2N = ɲ). Existing outputs are kept.
# usage: run_analogy_all.sh RUN_DIR
set -euo pipefail
RUN=${1:?}
STAGE=/home/gabriele/fable-upb-staging; R9=$STAGE/regression/upb_native_r9
OUT=$R9/runs/ANALOGY
mkdir -p "$RUN" "$OUT"
n=0
for d in "$R9"/runs/W2*-*/train "$R9"/runs/W1-*/train; do
  [[ -d "$d" ]] || continue
  name=$(basename "$(dirname "$d")")
  flag=""; [[ $name == W2H-* ]] && flag=ɡ; [[ $name == W2N-* ]] && flag=ɲ
  first=$(ls "$d"/checkpoint_*.pt 2>/dev/null | head -1); last=$(ls "$d"/checkpoint_*.pt 2>/dev/null | tail -1)
  [[ -n "$last" ]] || continue
  for ck in "$first" "$last"; do
    step=$(basename "$ck" .pt | sed 's/checkpoint_//')
    for w in raw ema; do
      [[ $step == 000000 && $w == ema ]] && continue
      o="$OUT/$name-$step-$w.json"
      [[ -s "$o" ]] && continue
      (cd "$R9/v2" && nice "$STAGE/cpu.sh" upbn/analogy.py "$ck" "$o" --weights "$w" ${flag:+--flag "$flag"}) > /dev/null
      n=$((n + 1))
    done
  done
done
python3 - "$OUT" "$n" > "$RUN/results.json" <<'PY'
import glob, json, sys
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    j = json.load(open(f))
    rows.append({"file": f.split("/")[-1], "arm": j["arm"], "step": j["step"], "weights": j["weights"], "verdict": j["verdict"],
                 "top1": j["seen"].get("top1"), "offset_cos": j["seen"].get("offset_cos"), "null_p95": j["null"]["offset_cos_p95"],
                 "flagged": {k: j["flagged"].get(k) for k in ("phones", "n", "top1", "offset_cos")}})
print(json.dumps({"status": "COMPLETE", "new": int(sys.argv[2]), "table": rows}, ensure_ascii=False, indent=1))
PY
cp "$RUN/results.json" "$OUT/SUMMARY.json"
