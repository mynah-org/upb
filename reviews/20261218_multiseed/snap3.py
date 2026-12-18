import json
from pathlib import Path
from collections import defaultdict
H=Path.home()
for tag in ("S11","S23"):
    arm=f"SEQSTEP3TRIM2-{tag}PV500-EMA"
    rec=json.load(open(H/f"upb-runtime/exp/nc1/{arm}/{arm}_preserve/recognition.json"))
    agg=defaultdict(lambda:[0,0]); agg2=defaultdict(lambda:[0,0])
    for it in rec["items"]:
        k=(it["condition"],it["language"]); agg[k][0]+=it["edits"]; agg[k][1]+=it["ref_len"]
        k2=(it["seed"],it["language"]); agg2[k2][0]+=it["edits"]; agg2[k2][1]+=it["ref_len"]
    ok=all(abs(agg[(k.split("|")[0],k.split("|")[1])][0]/agg[(k.split("|")[0],k.split("|")[1])][1]-v["per"])<1e-12 for k,v in rec["by_condition_language"].items())
    print(tag,"pooled PER recomputation matches by_condition_language:",ok)
    valid={l for l,v in rec["valid_languages"].items() if v}
    for seed in (11,29):
        pers={l:agg2[(seed,l)][0]/agg2[(seed,l)][1] for l in sorted(valid)}
        print(tag,"seed",seed,"macroPER(valid)=",round(sum(pers.values())/len(pers),6),{l:round(x,4) for l,x in pers.items()})
