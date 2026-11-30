#!/usr/bin/env python3
"""Causal-window feasibility probe for phone state and within-phone progress."""
import json, os, sys, random
from pathlib import Path
import numpy as np, soundfile as sf, torch, safetensors.torch
from torch import nn
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts.data.audio_utils import convert_audio
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models
ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; DATA=ROOT/'datasets/doreco_beja_quantity'; OUT=ROOT/'artifacts/phase6_causal_probe'; SR=24000; FPS=12.5; W=4
def wav(p):
 x,sr=sf.read(p,dtype='float32'); x=x.mean(1) if x.ndim==2 else x; return convert_audio(torch.from_numpy(x)[None,:],sr,SR,1).clamp(-1,1)
def main():
 OUT.mkdir(parents=True,exist_ok=True); rows=[json.loads(x) for x in (DATA/'metadata.jsonl').read_text().splitlines()]; args=TrainArgs(model_config='model.yaml',start_from_pretrained=True,run_dir=Path('/tmp/upb-p6-probe'),batch_size=1,grad_accum_steps=1,max_steps=1,compile=False,flow=FlowArgs(type='lsd'),optim=OptimArgs(type='adamw'),sample_sentences=[]); os.chdir(MODEL); model,mimi,_=build_models(args); dev=torch.device('cuda'); model,mimi=model.to(dev),mimi.to(dev); model.eval(); mimi.eval(); feats=[];
 with torch.no_grad():
  for row in rows:
   x=wav(row['audio']); lat=mimi.encode_to_latent(x[None].to(dev)).float().cpu()[0].numpy(); labels=np.zeros(lat.shape[0],dtype=np.int64); prog=np.zeros(lat.shape[0],dtype=np.float32)
   for t in row['targets']:
    lo=max(0,int(float(t['start_s'])*FPS)); hi=min(lat.shape[0],int(float(t['end_s'])*FPS)+1); cls=2 if t['type']=='long' else 1; labels[lo:hi]=cls
    if hi>lo: prog[lo:hi]=np.linspace(0,1,hi-lo,endpoint=False,dtype=np.float32)
   causal=np.stack([np.pad(lat[:i+1],((max(0,W-i-1),0),(0,0)),mode='constant')[-W:].reshape(-1) for i in range(lat.shape[0])]);
   for i in range(lat.shape[0]): feats.append({'x':causal[i],'y':labels[i],'p':prog[i],'split':row['split']})
 X=np.stack([a['x'] for a in feats]); y=np.array([a['y'] for a in feats]); p=np.array([a['p'] for a in feats]); tr=np.array([a['split']=='train' for a in feats]); te=~tr; mu=X[tr].mean(0); sd=X[tr].std(0); sd[sd<1e-5]=1; X=(X-mu)/sd; xt=torch.tensor(X,dtype=torch.float32,device=dev); yt=torch.tensor(y,device=dev); pt=torch.tensor(p,dtype=torch.float32,device=dev)
 def fit(net,name):
  opt=torch.optim.AdamW(net.parameters(),lr=0.01,weight_decay=1e-3); counts=torch.bincount(yt[tr],minlength=3).float(); cw=counts.sum()/(3*counts.clamp(min=1));
  for _ in range(500):
   opt.zero_grad(); logits,pr=net(xt[tr]); loss=nn.functional.cross_entropy(logits,yt[tr],weight=cw)+0.5*nn.functional.mse_loss(pr[yt[tr]>0],pt[tr][yt[tr]>0]); loss.backward(); opt.step()
  with torch.no_grad(): logits,pr=net(xt); pred=logits.argmax(1);
  def met(mask):
   yy=yt[mask]; pp=pred[mask]; cm=torch.zeros((3,3),dtype=torch.int64,device=dev)
   for a,b in zip(yy,pp): cm[a,b]+=1
   active=yy>0; return {'n':int(mask.sum()),'accuracy':float((pp==yy).float().mean()),'confusion':cm.cpu().tolist(),'active_progress_mae':float((pr[mask][active]-pt[mask][active]).abs().mean()) if active.any() else None}
  return {'name':name,'train':met(tr),'test':met(te),'parameters':sum(p.numel() for p in net.parameters())}
 class Linear(nn.Module):
  def __init__(self): super().__init__(); self.fc=nn.Linear(W*32,3); self.pr=nn.Linear(W*32,1)
  def forward(self,x): return self.fc(x),self.pr(x).squeeze(1)
 class MLP(nn.Module):
  def __init__(self): super().__init__(); self.body=nn.Sequential(nn.Linear(W*32,128),nn.GELU(),nn.Linear(128,64),nn.GELU()); self.fc=nn.Linear(64,3); self.pr=nn.Linear(64,1)
  def forward(self,x): h=self.body(x); return self.fc(h),self.pr(h).squeeze(1)
 lin=Linear().to(dev); mlp=MLP().to(dev); linear_result=fit(lin,'linear'); mlp_result=fit(mlp,'mlp'); safetensors.torch.save_file({'body.0.weight':mlp.body[0].weight.detach().cpu(),'body.0.bias':mlp.body[0].bias.detach().cpu(),'body.2.weight':mlp.body[2].weight.detach().cpu(),'body.2.bias':mlp.body[2].bias.detach().cpu(),'fc.weight':mlp.fc.weight.detach().cpu(),'fc.bias':mlp.fc.bias.detach().cpu(),'pr.weight':mlp.pr.weight.detach().cpu(),'pr.bias':mlp.pr.bias.detach().cpu(),'feature_mean':torch.tensor(mu,dtype=torch.float32),'feature_std':torch.tensor(sd,dtype=torch.float32)},str(OUT/'controller_mlp.safetensors'))
 result={'status':'COMPLETE','frames':len(feats),'train_frames':int(tr.sum()),'test_frames':int(te.sum()),'train_speaker':'Beja speaker AA','test_speaker':'Beja speaker ZH','window_frames':W,'window_seconds':W/FPS,'linear':linear_result,'mlp':mlp_result,'controller_checkpoint':str(OUT/'controller_mlp.safetensors'),'caveat':'Uses real-speech DoReCo labels to test causal observability; does not prove generated-state observability or phonetic controllability.'}; (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
