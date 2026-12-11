"""A20H: a results.json that points at the A20 evaluation seed-11 wavs of held+fac / held+upb / held+table / ceil+facc (absolute
paths; the A20 run directory is read only), so kab_probe_score.py can export per-token judgements (--tokens-out) for the paired
A20H readout. usage: mk_a20_rescore.py OUT_RESULTS.json"""
import json, sys
from pathlib import Path
G = Path.home() / "upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/A20-eval-20261205T004634Z/gen"
r = json.load(open(G / "results.json"))
keep = {"held+fac", "held+upb", "held+table", "ceil+facc"}
recs = [{**x, "file": str(G / x["file"])} for x in r["records"] if x["model"] in keep]
assert len(recs) == 4 * 297 and all(Path(x["file"]).exists() for x in recs)
json.dump({"status": "COMPLETE", "schema": "kab-access/1", "source": str(G), "references": r["references"], "records": recs}, open(sys.argv[1], "w"), ensure_ascii=False)
print(len(recs))
