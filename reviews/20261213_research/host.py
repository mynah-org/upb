import json,collections,os
X=os.path.expanduser("~/upb-runtime/exp/nc1/")
for seed in ("PXZS1","PXZS2","PXZS3","PXZS4"):
    line={}
    for s,suf in ((0,"-M000"),(0.5,"-M050"),(0.75,"-M075"),(1.0,""),(1.25,"-M125"),(1.5,"-M150")):
        try: rows=[json.loads(l) for l in open(X+seed+suf+"/id_zx.jsonl")]
        except Exception: continue
        for sym,base in (("zˤ","z"),("ðˤ","ð"),("ð","ð"),("z","z"),("s","s")):
            r=[x for x in rows if x["sym"]==sym]
            if r: line.setdefault(sym,[]).append("%d/%d (p %.2f)"%(sum(1 for x in r if x.get("decode_symbol")==base),len(r),sum(x["max_post"].get(base,0) for x in r)/len(r)))
    print("==",seed,"decoded as its own base at strength 0, 0.5, 0.75, 1, 1.25, 1.5")
    for k,v in line.items(): print("   %-3s %s"%(k,"  ".join(v)))
