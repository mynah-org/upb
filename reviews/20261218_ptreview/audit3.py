import json,sys
sys.path.insert(0,"/tmp/ptnasal18")
import numpy as np, feat_candidates as F, probe_fit as PF
S="/tmp/ptnasal18"
pc=json.load(open(f"{S}/probe_config_frozen.json"))
rm,rs,rw,layers=PF.load(f"{S}/r1_hidden"); em,es,ew,_=PF.load(f"{S}/eval_hidden")
li={L:i for i,L in enumerate(layers)}; rp_={"span":rs,"win":rw}; ep_={"span":es,"win":ew}
for cell,(pos_tok,neg_tok) in PF.CELLS.items():
    cfg=pc[cell]; pool,L,rel=cfg["pooling"],int(cfg["layer"]),float(cfg["rel"])
    Xr=rp_[pool][:,li[L],:]; a=np.array([str(m["sym"]).replace(chr(720),"")==pos_tok for m in rm]); b=np.array([str(m["sym"]).replace(chr(720),"")==neg_tok for m in rm])
    fit=PF.fit_lda(Xr[a],Xr[b],rel); t=PF.best_threshold(list(PF.score(Xr[a],fit)),list(PF.score(Xr[b],fit)))
    Xe=ep_[pool][:,li[L],:]; sc=PF.score(Xe,fit)
    ea=np.array([str(m["sym"]).replace(chr(720),"")==pos_tok for m in em]); eb=np.array([str(m["sym"]).replace(chr(720),"")==neg_tok for m in em])
    sp,sn=sc[ea],sc[eb]; sd=float(np.std(np.concatenate([sp,sn])))
    print(cell,"t0=",round(float(t),3),"score_sd=",round(sd,3),"n=",len(sp),len(sn))
    for k in (-0.5,-0.25,-0.1,0,0.1,0.25,0.5):
        tt=t+k*sd; rec=float(np.mean(sp>=tt)); fa=float(np.mean(sn>=tt))
        print(f"  shift {k:+.2f}sd rec={rec:.3f} fa={fa:.3f} ba={(rec+1-fa)/2:.3f}")
