import json, math, sys
sys.path.insert(0, "/tmp/ptnasal18")
import numpy as np
import feat_candidates as F, probe_fit as PF, confirmatory as CF
from pathlib import Path
S="/tmp/ptnasal18"; N="/home/gabriele/upb-runtime/readout-input-r0r5/night2/ptnasal"
probe_cfg=json.load(open(f"{S}/probe_config_frozen.json")); feat_cfg=json.load(open(f"{S}/feat_config_frozen.json"))
r1_meta,r1_span,r1_win,layers=PF.load(f"{S}/r1_hidden"); li={L:i for i,L in enumerate(layers)}
r1_pools={"span":r1_span,"win":r1_win}
def post_token_values(extract, cell, feat):
    pos_tok,neg_tok=F.CELLS[cell]; out={}
    for line in open(extract,encoding="utf-8"):
        if not line.strip(): continue
        r=json.loads(line); sym=str(r.get("sym","")).replace(chr(720),"")
        if sym not in (pos_tok,neg_tok): continue
        fv=F.features(r,cell); out[(str(r.get("filename")),int(r.get("j")))]=None if fv is None else fv[feat]
    return out
def mcnemar(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); return min(1.0,2*sum(math.comb(n,i) for i in range(k+1))*0.5**n)
arms={}
for arm in ("zs","fs0","s11","s23","seq3"):
    gm,gs,gw,_=PF.load(f"{S}/gen_{arm}"); gp={"span":gs,"win":gw}
    legs={}
    for cell,(pos_tok,neg_tok) in PF.CELLS.items():
        cfg=probe_cfg[cell]; pool,L,rel=cfg["pooling"],int(cfg["layer"]),float(cfg["rel"])
        Xr=r1_pools[pool][:,li[L],:]; rp=np.array([str(m["sym"]).replace(chr(720),"")==pos_tok for m in r1_meta]); rn=np.array([str(m["sym"]).replace(chr(720),"")==neg_tok for m in r1_meta])
        fit=PF.fit_lda(Xr[rp],Xr[rn],rel); t=PF.best_threshold(list(PF.score(Xr[rp],fit)),list(PF.score(Xr[rn],fit)))
        gs_scores=PF.score(gp[pool][:,li[L],:],fit)
        smap={(str(m["filename"]),int(m["j"])):float(gs_scores[i]) for i,m in enumerate(gm)}
        legs[cell]=(t,smap)
    arms[arm]={}
    for cell,(pos_tok,neg_tok) in PF.CELLS.items():
        feat=feat_cfg[cell]
        r1_per,_=CF.posterior_values(f"{N}/real_pt_all.jsonl",f"{N}/panel_pt_r1.jsonl",cell,feat)
        fp=[v for s in r1_per for v in r1_per[s][0]]; fn=[v for s in r1_per for v in r1_per[s][1]]; pt=F.best_threshold(fp,fn)
        pvals=post_token_values(f"{S}/gen_{arm}.jsonl",cell,feat)
        t,smap=legs[cell]; joint={}
        for (fnm,j),pv in pvals.items():
            sv=smap.get((fnm,j))
            if pv is None or sv is None: joint[(fnm,j)]=None
            else: joint[(fnm,j)]=(pv>=pt and sv>=t)
        arms[arm][cell]=joint
out={}
for cell in ("atilde","utilde"):
    pos_tok=PF.CELLS[cell][0]
    # keys are pos tokens only? joint dict includes neg too; restrict by checking token sym via seq3 meta later - instead use all keys common and also need class; rebuild class map from gen_s11 meta
    out[cell]={}
    pairs=[("s11","fs0"),("s23","fs0"),("seq3","s23"),("zs","fs0"),("s11","zs"),("seq3","fs0")]
    gm,_,_,_=PF.load(f"{S}/gen_s11"); clsmap={(str(m["filename"]),int(m["j"])):str(m["sym"]).replace(chr(720),"") for m in gm}
    for a,b in pairs:
        ja,jb=arms[a][cell],arms[b][cell]
        discord_ab=discord_ba=na=nb=0
        for k in ja:
            if clsmap.get(k)!=pos_tok: continue
            if ja[k] is None or jb.get(k) is None: continue
            na+=ja[k]; nb+=jb[k]
            if ja[k] and not jb[k]: discord_ab+=1
            elif jb[k] and not ja[k]: discord_ba+=1
        out[cell][f"{a}-{b}"]={"a_only":discord_ab,"b_only":discord_ba,"a_pos":int(na),"b_pos":int(nb),"mcnemar_p":mcnemar(discord_ab,discord_ba)}
print(json.dumps(out,indent=1))
open("/tmp/ptreview18/audit2_paired.json","w").write(json.dumps(out,indent=1))
# eval threshold sweep, atilde f5 + both frozen probes
ev_per,cnt=CF.posterior_values(f"{S}/eval_hidden.jsonl",f"{S}/panel_pt_eval.jsonl","atilde","f5_diph_pair_twin")
fp=[v for s in ev_per for v in ev_per[s][0]]; fn=[v for s in ev_per for v in ev_per[s][1]]
r1_per,_=CF.posterior_values(f"{N}/real_pt_all.jsonl",f"{N}/panel_pt_r1.jsonl","atilde","f5_diph_pair_twin")
rfp=[v for s in r1_per for v in r1_per[s][0]]; rfn=[v for s in r1_per for v in r1_per[s][1]]; t0=F.best_threshold(rfp,rfn)
print("atilde f5 eval sweep t0=",t0)
for d in (-0.5,-0.3,-0.2,-0.1,0,0.1,0.2,0.3,0.5):
    t=t0+d; rec=sum(v>=t for v in fp)/len(fp); fa=sum(v>=t for v in fn)/len(fn)
    print(f" d={d:+.1f} rec={rec:.3f} fa={fa:.3f} ba={(rec+1-fa)/2:.3f}")
