#!/usr/bin/env python3
"""Passive domain-gap probe: real-speech controller on generated latent history."""
import json, os, sys
from collections import deque
from pathlib import Path
import safetensors.torch, torch
from torch import nn
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts import TTSModel
ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; CTRL=ROOT/'artifacts/phase6_causal_probe/controller_mlp.safetensors'; OUT=ROOT/'artifacts/phase6_controller_gap'; VOICE=ROOT/'voices/alba-mackenna/casual.wav'; W=4
class MLP(nn.Module):
 def __init__(self): super().__init__(); self.body=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,64),nn.GELU()); self.fc=nn.Linear(64,3); self.pr=nn.Linear(64,1)
 def forward(self,x): h=self.body(x); return self.fc(h),self.pr(h).squeeze(1)
def one(model,state,text,seed,controller,ctrl):
 hist=deque(maxlen=W); rec=[]; orig=model._run_flow_lm_and_increment_step
 @torch.no_grad()
 def wrapped(*args,**kw):
  bb=kw.get('backbone_input_latents'); tt=kw.get('text_tokens'); ac=kw.get('audio_conditioning'); isgen=bb is not None and bb.shape[1]==1 and (tt is None or tt.shape[1]==0) and (ac is None or ac.shape[1]==0)
  if isgen:
   v=bb[0,0].detach().float().cpu(); input_nan=bool(torch.isnan(v).any()); v=torch.nan_to_num(v); hist.append(v); arr=torch.stack(list(hist)); x=torch.zeros(W,32); x[-arr.shape[0]:]=arr; x=((x.reshape(1,-1).to(model.device)-ctrl['mu'])/ctrl['sd']).to(model.device); logits,progress=controller(x); prob=logits.softmax(-1)[0]; rec.append({'step':len(rec),'input_was_bos_nan':input_nan,'latent_norm':float(v.norm()),'prediction':int(prob.argmax()),'probabilities':prob.cpu().tolist(),'progress':float(progress[0]),'feature_mean':float(x.mean())})
  return orig(*args,**kw)
 model._run_flow_lm_and_increment_step=wrapped
 try:
  torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); model.generate_audio(state,text,frames_after_eos=3,copy_state=True)
 finally: model._run_flow_lm_and_increment_step=orig
 return rec
def main():
 OUT.mkdir(parents=True,exist_ok=True); os.chdir(MODEL); model=TTSModel.load_model(config='model.yaml').to('cuda').eval(); state=model.get_state_for_audio_prompt(str(VOICE)); w=safetensors.torch.load_file(str(CTRL),device='cuda'); controller=MLP().to('cuda').eval(); controller.load_state_dict({k:v for k,v in w.items() if k in controller.state_dict()}); ctrl={'mu':w['feature_mean'].to('cuda'),'sd':w['feature_std'].to('cuda')}; rows=[]
 for text in ('b a b','b aː b'):
  for seed in (11,29): rows.append({'text':text,'seed':seed,'steps':one(model,state,text,seed,controller,ctrl)})
 result={'status':'COMPLETE','records':rows,'interpretation':'Passive only: controller never changes generation. Predictions expose real-to-generated latent domain gap; no phonetic claim.'}; (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
