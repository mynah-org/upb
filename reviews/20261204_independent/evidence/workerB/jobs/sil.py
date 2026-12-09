import json,sys,collections,numpy as np,soundfile as sf
d=sys.argv[1]
def parts(path):
    w,sr=sf.read(path,dtype="float32"); w=w if w.ndim==1 else w.mean(1)
    hop=int(0.02*sr); n=len(w)//hop
    if n<3: return None
    e=np.sqrt((w[:n*hop].reshape(n,hop)**2).mean(1)+1e-12); thr=max(e.max()*0.05,1e-4)
    act=np.where(e>thr)[0]
    if len(act)==0: return None
    lead=act[0]*0.02; trail=(n-1-act[-1])*0.02; span=(act[-1]-act[0]+1)*0.02
    inner=((e[act[0]:act[-1]+1]<=thr).sum())*0.02
    return dict(total=n*0.02,lead=lead,trail=trail,span=span,inner_pause=inner)
import os
for name,key in ((("results.json","condition"),) if len(sys.argv)>2 else (("replay_results.json","condition"),("results.json",None))):
    r=json.load(open(d+"/"+name)); agg=collections.defaultdict(lambda: collections.defaultdict(list))
    for rec in r["records"]:
        if "file" not in rec: continue
        if key is None and rec["condition"]!="orig": continue
        p=parts(d+"/"+rec["file"])
        if p is None: continue
        k=rec["model"]+("|"+rec["language"] if key else "|beja")
        for a,b in p.items(): agg[k][a].append(b)
        if key is None: agg[k]["real"].append(rec["real_duration_s"])
    print("##",name)
    for k in sorted(agg): print("%-22s n=%d "%(k,len(agg[k]["total"]))+" ".join("%s=%.2f"%(a,np.mean(b)) for a,b in agg[k].items()))
