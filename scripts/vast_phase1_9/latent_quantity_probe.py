#!/usr/bin/env python3
"""Speaker-disjoint linear probe for DoReCo quantity information in Mimi latents."""
import json, os, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch import nn
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts.data.audio_utils import convert_audio
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models

ROOT=Path('/root/upb-remote'); DATA=ROOT/'datasets/doreco_quantity/metadata.jsonl'; OUT=ROOT/'artifacts/phase5_latent_probe'; SR=24000; FPS=12.5
def main():
    OUT.mkdir(parents=True,exist_ok=True); os.chdir(ROOT/'hf_v3')
    rows=[json.loads(x) for x in DATA.read_text().splitlines()]
    args=TrainArgs(model_config='model.yaml',start_from_pretrained=True,run_dir=Path('/tmp/upb-p5-probe'),batch_size=1,grad_accum_steps=1,max_steps=1,compile=False,flow=FlowArgs(type='lsd'),optim=OptimArgs(type='adamw'),sample_sentences=[])
    model,mimi,_=build_models(args); dev=torch.device('cuda'); model,mimi=model.to(dev),mimi.to(dev); model.eval(); mimi.eval()
    feats=[]; skipped=[]
    with torch.no_grad():
      for ix,row in enumerate(rows):
        try:
          wav,sr=sf.read(row['audio'],dtype='float32'); wav=wav.mean(axis=1) if wav.ndim==2 else wav
          wav=convert_audio(torch.from_numpy(wav)[None,:],sr,SR,1).clamp(-1,1)
          lat=mimi.encode_to_latent(wav[None].to(dev)).float().cpu()[0]
          for ti,t in enumerate(row['targets']):
            lo=max(0,int(float(t['start_s'])*FPS)-1); hi=min(lat.shape[0],int(float(t['end_s'])*FPS)+2)
            if hi<=lo: continue
            band=lat[lo:hi]
            feats.append({'x':torch.cat([band.mean(0),band.std(0),torch.tensor([band.shape[0]],dtype=torch.float32)]).numpy(),'y':int(t['type']=='long'),'split':row['split'],'speaker':row['speaker'],'id':row['id'],'phone_duration_s':float(t['duration_s'])})
        except Exception as e: skipped.append({'id':row['id'],'error':f'{type(e).__name__}: {e}'})
        if (ix+1)%40==0: print('encoded',ix+1,'/',len(rows),flush=True)
    X=np.stack([a['x'] for a in feats]); y=np.array([a['y'] for a in feats]); tr=np.array([a['split']=='train' for a in feats]); te=~tr
    # Standardize from train only, then fit a tiny linear probe on the GPU.
    mu=X[tr].mean(0); sd=X[tr].std(0); sd[sd<1e-5]=1; Xz=(X-mu)/sd
    xt=torch.tensor(Xz,dtype=torch.float32,device=dev); yt=torch.tensor(y,dtype=torch.float32,device=dev)
    clf=nn.Linear(X.shape[1],1).to(dev); opt=torch.optim.AdamW(clf.parameters(),lr=0.03,weight_decay=1e-3)
    pos=float(y[tr].sum()); neg=float(tr.sum()-pos); weights=torch.tensor([neg/(pos+neg),pos/(pos+neg)],device=dev)
    for _ in range(600):
      opt.zero_grad(); logits=clf(xt[tr]).squeeze(1); loss=nn.functional.binary_cross_entropy_with_logits(logits,yt[tr],weight=weights[yt[tr].long()]); loss.backward(); opt.step()
    with torch.no_grad(): prob=torch.sigmoid(clf(xt).squeeze(1)).cpu().numpy()
    def metrics(mask):
      pred=(prob[mask]>=0.5).astype(int); yy=y[mask]; return {'n':int(mask.sum()),'accuracy':float((pred==yy).mean()),'long_recall':float(((pred==1)&(yy==1)).sum()/max(1,(yy==1).sum())),'short_recall':float(((pred==0)&(yy==0)).sum()/max(1,(yy==0).sum())),'mean_probability_long':float(prob[mask][yy==1].mean()),'mean_probability_short':float(prob[mask][yy==0].mean())}
    result={'status':'COMPLETE','n_targets':len(feats),'train':metrics(tr),'test':metrics(te),'feature_dim':int(X.shape[1]),'train_speakers':sorted({a['speaker'] for a,m in zip(feats,tr) if m}),'test_speakers':sorted({a['speaker'] for a,m in zip(feats,te) if m}),'skipped':skipped,'caveat':'Probe establishes decodability in real-speech Mimi latents, not controllability of free-running generation.'}
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
