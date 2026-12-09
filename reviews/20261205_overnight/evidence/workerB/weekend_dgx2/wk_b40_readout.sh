#!/bin/bash
# B40 readout (CPU; PREREG_B40.md): confirm mode of wk_readout.sh on the combined hold set (candidate vs B11 / KC / Mixed23,
# seeds 11/12, WK_MODE=confirm, WK_GAIN_LOWER=1) + the supplementary host q|k panel (h1_score.py on the candidate's
# h1_qk_held outputs combined with the exact-identity CMERGE-gen Mixed23 / KC h1 outputs; u7_readout.panel, held-out units).
# usage: wk_b40_readout.sh RUN_DIR
RD=$1; S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend_dgx2; E=/home/gabriele/upb-remote-evacuation-20261129; mkdir -p $RD
C=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B40-cand-2* 2>/dev/null | sort | tail -1)
python3 -c "import json,sys;sys.exit(0 if json.load(open('$C/results.json')).get('status')=='COMPLETE' else 1)" 2>/dev/null || {
  python3 -c "import json;json.dump({'status':'SKIPPED','note':'no complete B40 candidate run (B40F or failed); see WKD2-B40-cand'},open('$RD/results.json','w'),indent=1)"; exit 0; }
NAME=$(python3 -c "import json;print(json.load(open('$W/B40_CANDIDATE.json'))['name'])")
WK_MODE=confirm WK_GAIN_LOWER=1 bash $W/wk_readout.sh $RD/core $C $S/weekend/shared/hold.json $NAME B40_hold $C/parity.json > $RD/core.log 2>&1
O=$W/out/B40_hold
if [ -s $C/h1/results.json ]; then
  python3 - $C/h1/results.json $E/worker-runtime/dgx2/runs/CMERGE-gen-20261204T164756Z/h1/results.json $O/h1_combined.json <<'PY'
import json, sys
from pathlib import Path
a, b, out = sys.argv[1:]
ja, jb = json.load(open(a)), json.load(open(b))
recs = [{**r, "file": str(Path(a).parent / r["file"])} for r in ja["records"]] + [{**r, "file": str(Path(b).parent / r["file"])} for r in jb["records"] if r["model"] in ("base", "kab_orig")]
json.dump({**{k: v for k, v in ja.items() if k != "records"}, "records": recs, "combined": [a, b]}, open(out, "w"), ensure_ascii=False, indent=1)
PY
  timeout 7200 $S/cpu.sh $S/regression/reuse_h1/h1_score.py $S/regression/u7_redundancy/items_u7.json $O/h1_combined.json $O/h1_scores.json > $O/h1_score.log 2>&1
  timeout 1200 $S/cpu.sh - $O/h1_scores.json $NAME $O/HOST_PANEL.json <<'PY' > $O/host_panel.log 2>&1
import collections, json, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/u7_redundancy"))
import u7_readout as UR
h1, name, out = sys.argv[1:]
systems = ["base", "kab_orig", name]
pn, rows = UR.panel(str(Path.home() / "fable-upb-staging/regression/u7_redundancy/items_u7.json"), h1, systems, ["host"], "q|k", lambda p: p["x_source"] == "heldout")
res = {"n_pairs": pn.get("n_pairs"), "n_units": pn.get("n_units"), "status": pn.get("status", "OK"), "systems": pn.get("systems"),
       "scope": "descriptive (no verified STIT calibration of the host q cell applied); cannot decide cross-language reuse"}
if not pn.get("status"):
    units = collections.defaultdict(list)
    for r in rows:
        units[r["unit"]].append(r)
    d = lambda s_: (lambda rs: (sum(r["cells"][(s_, "host")][0] for r in rs) - sum(r["cells"][(s_, "host")][1] for r in rs)) / len(rs) if rs else None)
    fa = lambda s_: (lambda rs: sum(r["cells"][(s_, "host")][1] for r in rs) / len(rs) if rs else None)
    for other in ("base", "kab_orig"):
        f = lambda rs, o=other: d(name)(rs) - d(o)(rs)
        g = lambda rs, o=other: fa(name)(rs) - fa(o)(rs)
        res[f"{name}-{other}"] = {"delta_d": round(f(rows), 3), "ci95": UR.boot(units, f), "delta_fa": round(g(rows), 3), "fa_ci95": UR.boot(units, g)}
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False); print(json.dumps(res))
PY
fi
python3 -c "
import json
r=json.load(open('$RD/core/results.json')) if __import__('os').path.exists('$RD/core/results.json') else {'status':'MISSING'}
h=json.load(open('$O/HOST_PANEL.json')) if __import__('os').path.exists('$O/HOST_PANEL.json') else {'status':'NOT_MEASURED'}
json.dump({'status':'COMPLETE' if r.get('status')=='COMPLETE' else 'INCONCLUSIVE','core':r,'host_panel':h},open('$RD/results.json','w'),indent=1,ensure_ascii=False)"
cat $RD/results.json; echo JOB_DONE
