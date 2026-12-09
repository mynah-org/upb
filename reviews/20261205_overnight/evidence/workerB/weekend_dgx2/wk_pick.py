#!/usr/bin/env python3
"""Weekend DGX2: freeze the B40 candidate from the dev decisions only (PREREG_B30.md / PREREG_B40.md), before any
held-out access. Order: the B30 selected arm (600-step export) if B30 cleared dev; else the B25 selected arm; else none
(B40F: matched controls only). Writes regression/weekend_dgx2/B40_CANDIDATE.json (refuses to overwrite) and prints
"NAME DELTA" or "NONE"."""
import glob, json, sys
from pathlib import Path
W = Path.home() / "fable-upb-staging/regression/weekend_dgx2"; out = W / "B40_CANDIDATE.json"
if out.exists():
    c = json.load(open(out)); print(c["name"] or "NONE", c["delta"] or ""); sys.exit(0)
E = Path.home() / "upb-remote-evacuation-20261129/worker-runtime"
pick = {"name": None, "delta": None, "source": None, "why": []}
d30, d25, d3m = W / "out/B30_dev/DECISION.json", W / "out/B25_dev/DECISION.json", W / "out/B30M_dev/DECISION.json"
cands = []   # B30 and B30M dev decisions together (PREREG_B30M): PASS first, lowest net harm, best worst lower bound
for tag, f, runglob, ename in (("B30", d30, "WKD2-B30-train-2*", lambda s: f"{s}600"), ("B30M", d3m, "WKD2-B30M-train-2*", lambda s: "b30m600")):
    if f.exists():
        d = json.load(open(f)); pick["why"].append(f"{tag} {d['status']} selected {d['selected']}")
        if d["selected"]:
            a = d["arms"][d["selected"]]; run = sorted(glob.glob(str(E / "dgx2*/runs" / runglob)))[-1]; n = ename(d["selected"])
            cands.append(((a["status"] != "PASS", (a["net_harm"].get("all") or {}).get("net_harm", 9), -(a["worst_lower_delta_d"] or -9)),
                          dict(name=n, delta=f"{run}/export/{n}/delta_{n}.safetensors", source=tag)))
if cands:
    pick.update(sorted(cands, key=lambda c: c[0])[0][1])
if not pick["name"] and d25.exists():
    d = json.load(open(d25)); pick["why"].append(f"B25 {d['status']} selected {d['selected']}")
    if d["selected"]:
        pick.update(name=d["selected"], delta=str(Path.home() / f"fable-upb-staging/weekend/shared/b25_deltas/delta_{d['selected']}.safetensors"), source="B25")
if pick["delta"]:
    import hashlib
    pick["delta_sha256"] = hashlib.sha256(Path(pick["delta"]).read_bytes()).hexdigest()
json.dump(pick, open(out, "w"), indent=1)
print(pick["name"] or "NONE", pick["delta"] or "")
