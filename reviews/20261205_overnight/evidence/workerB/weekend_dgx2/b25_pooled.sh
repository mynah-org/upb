#!/bin/bash
# SUPPLEMENTARY (reported, never deciding; PREREG_B25 decides on seed 11): B25 dev readout pooled over seeds 11 + 12 (the
# frozen readout keeps both seeds of an item in one unit). CPU. usage: b25_pooled.sh
E=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime; W=/home/gabriele/fable-upb-staging/regression/weekend_dgx2
A=$(ls -d $E/dgx2*/runs/WKD2-B25-gen-2* | sort | tail -1); B=$(ls -d $E/dgx2*/runs/WKD2-B25-gen-s12-2* | sort | tail -1)
GR=$W/supp_b25_pooled; [ -e $GR ] && { echo "exists $GR"; exit 1; }; mkdir -p $GR/dev
python3 - $A/dev $B/dev $GR/dev <<'PY'
import json, sys
from pathlib import Path
a, b, out = sys.argv[1:]
ja, jb = json.load(open(f"{a}/results.json")), json.load(open(f"{b}/results.json"))
recs = [{**r, "file": str(Path(a) / r["file"])} for r in ja["records"]] + [{**r, "file": str(Path(b) / r["file"])} for r in jb["records"]]
json.dump({**{k: v for k, v in ja.items() if k != "records"}, "seeds": [11, 12], "records": recs, "combined": [a, b]}, open(f"{out}/results.json", "w"), ensure_ascii=False, indent=1)
pa, pb = json.load(open(f"{a}/per.json")), json.load(open(f"{b}/per.json"))
json.dump({**{k: v for k, v in pa.items() if k != "items"}, "items": pa["items"] + pb["items"], "combined": [a, b]}, open(f"{out}/per.json", "w"), ensure_ascii=False, indent=1)
print("records", len(recs))
PY
ln -s $A/stress $GR/stress; cp $A/parity.json $GR/parity.json
bash $W/wk_readout.sh $W/supp_b25_pooled_rd $GR /home/gabriele/fable-upb-staging/weekend/shared/dev.json sum11,c75_75,c1_75,conflict B25_dev_pooled_SUPPLEMENTARY
