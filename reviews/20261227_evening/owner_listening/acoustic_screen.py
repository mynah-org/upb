#!/usr/bin/env python3
"""Lightweight Mac-local acoustic screen for owner listening feedback.
Numpy-only, uncalibrated: durations, energy envelope, pause structure,
rough autocorrelation F0 (median over voiced frames). NOT a STIT measure.
Usage: python3 acoustic_screen.py <gallery_dir> <out.json>"""
import json, sys, wave
from pathlib import Path
import numpy as np

def read_wav(p):
    with wave.open(str(p)) as w:
        sr=w.getframerate(); n=w.getnframes(); ch=w.getnchannels(); sw=w.getsampwidth()
        raw=w.readframes(n)
    if sw==2: x=np.frombuffer(raw,dtype=np.int16).astype(np.float64)/32768.0
    elif sw==4: x=np.frombuffer(raw,dtype=np.int32).astype(np.float64)/2147483648.0
    else: raise ValueError(f"unsupported sampwidth {sw}")
    if ch>1: x=x.reshape(-1,ch).mean(axis=1)
    return sr,x

def f0_median(x,sr):
    # 40ms frames, 20ms hop, autocorrelation 70-400 Hz, rough
    fl=int(0.04*sr); hop=int(0.02*sr); lo=int(sr/400); hi=int(sr/70)
    vals=[]
    for s in range(0,len(x)-fl,hop):
        f=x[s:s+fl]
        if np.sqrt(np.mean(f*f))<0.01: continue
        f=f-f.mean()
        ac=np.correlate(f,f,'full')[len(f)-1:]
        if ac[0]<=0: continue
        k=lo+int(np.argmax(ac[lo:hi]))
        if ac[k]/ac[0]>0.45: vals.append(sr/k)
    return float(np.median(vals)) if vals else None, len(vals)

def measures(p):
    sr,x=read_wav(p)
    dur=len(x)/sr
    rms=float(np.sqrt(np.mean(x*x))) if len(x) else 0.0
    # 20ms frame RMS; speech = frames within 25 dB of peak frame RMS
    fr=int(0.02*sr); nf=len(x)//fr
    e=np.array([np.sqrt(np.mean(x[i*fr:(i+1)*fr]**2)) for i in range(nf)]) if nf else np.array([])
    peak=e.max() if len(e) else 0.0
    speech=e>peak*10**(-25/20) if peak>0 else e>0
    idx=np.where(speech)[0]
    if len(idx):
        start=idx[0]*0.02; end=(idx[-1]+1)*0.02
        # internal pauses >=120ms
        gaps=[]; run=0
        act=speech[idx[0]:idx[-1]+1]
        for a in act:
            if a: 
                if run>=6: gaps.append(run*0.02)
                run=0
            else: run+=1
        if run>=6: gaps.append(run*0.02)
    else:
        start=end=0.0; gaps=[]
    # crest/energy dynamics on speech frames
    se=e[speech] if speech.any() else e
    dyn=float(20*np.log10(se.max()/max(se.mean(),1e-9))) if len(se) and se.mean()>0 else None
    med,nv=f0_median(x,sr)
    return dict(duration_s=round(dur,2), rms_dbfs=round(20*np.log10(rms+1e-12),1),
                speech_s=round(end-start,2), lead_s=round(start,2), trail_s=round(dur-end,2),
                n_pauses_ge120ms=len(gaps), max_pause_s=round(max(gaps),2) if gaps else 0.0,
                dyn_peak_to_mean_db=round(dyn,1) if dyn is not None else None,
                f0_median_hz=round(med,1) if med else None, f0_frames=nv)
if __name__=='__main__':
    gal=Path(sys.argv[1]); m=json.load(open(gal/'manifest.json'))
    out={}
    for r in m['rows']:
        if r['language'] not in ('it','ar'): continue
        rec={'category':r['category'],'target_text':r.get('target_text') or r.get('text')}
        for role in ('prompt','reference','generated'):
            node=r.get(role)
            if isinstance(node,dict):
                p=node.get('player') or (node.get('audio') or {}).get('player')
            else: p=node
            if p and (gal/p).exists():
                try: rec[role]=measures(gal/p)
                except Exception as ex: rec[role]=f'ERR {ex}'
        out[r['id']]=rec
    Path(sys.argv[2]).write_text(json.dumps(out,indent=1,ensure_ascii=False))
    print(f"wrote {len(out)} rows")
