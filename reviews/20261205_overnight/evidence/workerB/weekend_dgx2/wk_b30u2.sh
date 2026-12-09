#!/bin/bash
# B30U second seed, conditional (PREREG_B30U.md): runs b30u_train.sh with WK_SEED=20261202 (name b30u2, combined dev set built
# on the B30U seed-1 run) UNLESS seed 1 is a clear FAIL by the preregistered rule: point delta d (b30u - c1_75) <= 0 on ALL
# three lost cells (ta ɻ|r, ta ɭ|l, kab ðˤ|ð), or kab q|k (b30u - c1_75) upper 95 < 0. usage: wk_b30u2.sh RUN_DIR
RD=$1; W=/home/gabriele/fable-upb-staging/regression/weekend_dgx2; mkdir -p $RD
python3 - $W/out/B30U_dev/PAIRED.json $RD/clear_fail_check.json <<'PY'
import json, sys
from pathlib import Path
p, out = sys.argv[1:]
if not Path(p).exists():
    json.dump({"decision": "BLOCKED", "why": "no B30U paired readout"}, open(out, "w")); sys.exit(0)
c = json.load(open(p))["paired"].get("c1_75", {})
g = lambda k: (c.get(k) or {}).get("cand_minus_x_d")
lost = {k: g(k) for k in ("ta|ɻ|r", "ta|ɭ|l", "kab|ðˤ|ð")}
q = c.get("kab|q|k") or {}
clear = all(v is not None and v <= 0 for v in lost.values()) or (q.get("ci95") and q["ci95"][1] < 0)
json.dump({"decision": "CLEAR_FAIL" if clear else "RUN_SEED2", "lost_cells_vs_c1_75": lost, "qk_vs_c1_75": q}, open(out, "w"), indent=1, ensure_ascii=False)
PY
D=$(python3 -c "import json;print(json.load(open('$RD/clear_fail_check.json'))['decision'])")
cat $RD/clear_fail_check.json
if [ "$D" != RUN_SEED2 ]; then
  python3 -c "import json;json.dump({'status':'SKIPPED','taxonomy':'BLOCKED' if '$D'=='BLOCKED' else 'FAIL','note':'second seed not run: $D (PREREG_B30U rule)','check':json.load(open('$RD/clear_fail_check.json'))},open('$RD/results.json','w'),indent=1)"
  exit 0
fi
WK_SEED=20261202 WK_BASE_RUN=WKD2-B30U-train exec bash $W/b30u_train.sh $RD
