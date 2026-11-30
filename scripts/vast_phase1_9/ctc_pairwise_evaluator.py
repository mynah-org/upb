#!/usr/bin/env python3
"""Pairwise CTC phonetic audit.

Scores alternative phone strings independently instead of forcing the intended
label.  Real phone tiers are used only to calibrate the direction and overlap
of the score margin; generated audio is evaluated without copying reference
timestamps.
"""
import json, math, os, re, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

ROOT = Path('/root/upb-remote')
DATA = Path(os.environ.get('UPB_PAIR_DATA', str(ROOT/'datasets/doreco_beja_quantity')))
GEN = Path(os.environ.get('UPB_PAIR_GEN', str(ROOT/'artifacts/phase8_timeline_conditioner_eval')))
OUT = Path(os.environ.get('UPB_PAIR_OUT', str(ROOT/'artifacts/phase8_ctc_pairwise')))
RECON = Path(os.environ['UPB_PAIR_RECON_DIR']) if os.environ.get('UPB_PAIR_RECON_DIR') else None
SHORT = os.environ.get('UPB_PAIR_SHORT', 'a')
LONG = os.environ.get('UPB_PAIR_LONG', 'aː')
MODEL = os.environ.get('UPB_PAIR_MODEL', 'facebook/wav2vec2-lv-60-espeak-cv-ft')
SR = 16000

def read(path):
    x, sr = sf.read(path, dtype='float32')
    if x.ndim == 2: x = x.mean(1)
    if sr != SR: x = resample_poly(x, SR, sr).astype('float32')
    return np.asarray(x, dtype='float32')

class CTC:
    def __init__(self):
        self.p = Wav2Vec2Processor.from_pretrained(MODEL)
        self.m = Wav2Vec2ForCTC.from_pretrained(MODEL).cuda().eval()
        self.blank = int(self.p.tokenizer.pad_token_id)
    @torch.no_grad()
    def logits(self, x):
        z = self.p(x, sampling_rate=SR, return_tensors='pt').input_values.cuda()
        return self.m(z).logits[0].float().cpu()
    def ids(self, toks):
        return [int(self.p.tokenizer.convert_tokens_to_ids(t)) for t in toks]
    def score(self, logits, toks):
        ids = self.ids(toks)
        if any(x == self.p.tokenizer.unk_token_id for x in ids): return None
        lp = torch.log_softmax(logits, -1); ext=[self.blank]
        for x in ids: ext += [x, self.blank]
        T,S=lp.shape[0],len(ext); neg=-1e9
        dp=torch.full((T,S),neg); dp[0,0]=lp[0,ext[0]]
        if S>1: dp[0,1]=lp[0,ext[1]]
        for t in range(1,T):
            for s in range(S):
                best=dp[t-1,s]
                if s: best=max(best,dp[t-1,s-1])
                if s>1 and ext[s]!=self.blank and ext[s]!=ext[s-2]: best=max(best,dp[t-1,s-2])
                dp[t,s]=best+lp[t,ext[s]]
        return float(max(dp[-1,-1],dp[-1,-2])/max(1,T))
    def decode(self, logits): return self.p.decode(logits.argmax(-1).tolist())

def pair(ctc, x, a, b):
    lg=ctc.logits(x); sa=ctc.score(lg,a); sb=ctc.score(lg,b)
    return {'a':sa,'b':sb,'margin_a_minus_b':None if sa is None or sb is None else sa-sb,'decoded':ctc.decode(lg)}

def main():
    OUT.mkdir(parents=True, exist_ok=True); c=CTC(); real=[]
    rows=[json.loads(x) for x in (DATA/'metadata.jsonl').read_text().splitlines()]
    if RECON:
        items=[]
        for speaker in sorted({r['speaker'] for r in rows}):
            for typ in ('short','long'):
                pool=[r for r in rows if r['speaker']==speaker and any(t['type']==typ for t in r.get('targets',[]))]
                for r in pool[:20]: items.append((r,next(t for t in r['targets'] if t['type']==typ)))
        iterable=((r,t,RECON/f'recon_{i:03d}.wav') for i,(r,t) in enumerate(items))
    else:
        iterable=((r,t,None) for r in rows for t in r.get('targets',[]) if t['type'] in ('short','long'))
    for seen,(r,t,recon_path) in enumerate(iterable):
        if seen >= 120: break
        x=read(recon_path or r['audio']); lo=max(0,int((t['start_s']-.12)*SR)); hi=min(len(x),int((t['end_s']+.12)*SR))
        q=pair(c,x[lo:hi],[SHORT],[LONG])
        real.append({'speaker':r['speaker'],'type':t['type'],'duration_s':t['duration_s'],'source':'reconstruction' if recon_path else 'real',**q})
    generated=[]
    for p in sorted(GEN.glob('*.wav')):
        m=re.search(r'_(short|long)_s(\d+)',p.name)
        if not m: continue
        # Candidate carriers are fixed by the filename's experiment family.
        carrier=['b',SHORT,'b'] if m.group(1)=='short' else ['b',LONG,'b']
        alt=['b',LONG,'b'] if m.group(1)=='short' else ['b',SHORT,'b']
        x=read(p); q=pair(c,x,carrier,alt)
        generated.append({'file':p.name,'requested':m.group(1),'requested_score':q['a'],'alternate_score':q['b'],'margin_requested_minus_alternate':q['margin_a_minus_b'],'decoded':q['decoded']})
    out={'status':'COMPLETE','model':MODEL,'short':SHORT,'long':LONG,'real':real,'generated':generated,'interpretation':'Pairwise monotonic CTC score margins; no target label is copied to generated audio. Calibration is required before promotion, and margins are not duration ground truth.'}
    (OUT/'results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n'); print(json.dumps({'status':'COMPLETE','real':len(real),'generated':len(generated)},indent=2))
if __name__=='__main__': main()
