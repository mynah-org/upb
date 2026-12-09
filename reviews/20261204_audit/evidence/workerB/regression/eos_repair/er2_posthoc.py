"""ER2 step 1 POST-HOC descriptive (not part of the pre-registered rule): trail-trimmed duration ratio and robust span."""
import json, sys, collections, random
import numpy as np
sys.argv += []
exec(open("eos_repair/er2_decompose.py").read().split("report = {")[0].replace("gen, st, out, models = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:]", "gen, st, out, models = Path(sys.argv[1]), Path(sys.argv[2]), None, sys.argv[3:]"))
for m in models:
    by = collections.defaultdict(list)
    for (mm, f, s) in R:
        if mm != m: continue
        a, b = feats(m, f, s), feats("base", f, s)
        if a and b: by[f].append((a, b))
    tt = [float(np.mean([(a["dur"]-a["trail"])/(b["dur"]-b["trail"])-1 for a,b in v])) for v in by.values() if all(b["dur"]-b["trail"]>0.5 for _,b in v)]; print("n trimmed", len(tt))
    sp = [float(np.mean([a["span"]-b["span"] for a,b in v])) for v in by.values() if all(b["span"]>1 for _,b in v)]
    mp = [float(np.mean([(a["maxpause"] or 0)-(b["maxpause"] or 0) for a,b in v])) for v in by.values()]
    tr = [float(np.mean([b["trail"]>0.6 for a,b in v])) for v in by.values()]; tra=[float(np.mean([a["trail"]>0.6 for a,b in v])) for v in by.values()]
    print(m, "trail-trimmed dur rel", boot(tt), "| span delta s (base span>1s)", boot(sp), "n", len(sp), "| maxpause delta", boot(mp), "| trail>0.6s base", round(np.mean(tr),3), "model", round(np.mean(tra),3))
