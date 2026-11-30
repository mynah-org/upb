#!/usr/bin/env python3
"""Oracle feasibility probe for causal per-frame capability conditioning.

The intervention is diagnostic only: it activates a fixed capability vector at
chosen generated Mimi frames after text prefill. It does not use timestamps at
inference and makes no phonetic correctness claim.
"""
import json, os, sys
from pathlib import Path
import numpy as np
import safetensors.torch
import soundfile as sf
import torch
from torch import nn
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts import TTSModel
ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; OUT=ROOT/'artifacts/phase6_oracle'; VOICE=ROOT/'voices/alba-mackenna/casual.wav'
class DynamicFlow(nn.Module):
 def __init__(self,base,vec,controller):
  super().__init__(); self.base=base; self.vec=vec; self.controller=controller
 def forward(self,cond,*args):
  if self.controller.active:
   cond=cond+self.controller.gain*self.vec.to(cond.device,cond.dtype)[None,:]
  return self.base(cond,*args)
def run(model,state,text,vec,schedule,gain,seed):
 controller=type('C',(),{})(); controller.active=False; controller.gain=gain; flow_orig=model.flow_lm.flow_net; model.flow_lm.flow_net=DynamicFlow(flow_orig,vec,controller).to(model.device)
 lat=[]; original_step=model._run_flow_lm_and_increment_step; gen_step={'n':0}
 @torch.no_grad()
 def wrapped(*args,**kwargs):
  bb=kwargs.get('backbone_input_latents'); tt=kwargs.get('text_tokens'); ac=kwargs.get('audio_conditioning')
  is_gen=bb is not None and bb.shape[1]==1 and (tt is None or tt.shape[1]==0) and (ac is None or ac.shape[1]==0)
  controller.active=is_gen and gen_step['n'] in schedule
  out=original_step(*args,**kwargs)
  if is_gen:
   lat.append(out[0].detach().float().cpu().reshape(-1)); gen_step['n']+=1
  controller.active=False
  return out
 model._run_flow_lm_and_increment_step=wrapped
 try:
  torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); audio=model.generate_audio(state,text,frames_after_eos=3,copy_state=True).detach().float().cpu().reshape(-1); return audio,torch.stack(lat) if lat else torch.empty(0,32)
 finally:
  model._run_flow_lm_and_increment_step=original_step; model.flow_lm.flow_net=flow_orig
def main():
 OUT.mkdir(parents=True,exist_ok=True); os.chdir(MODEL); model=TTSModel.load_model(config='model.yaml').to('cuda').eval(); state=model.get_state_for_audio_prompt(str(VOICE));
 # A prior learned quantity residual is only a fixed capability direction for
 # this causal-path test; it is not treated as a validated phonetic adapter.
 vec=safetensors.torch.load_file(str(ROOT/'artifacts/phase5_quantity_train/local_phone_alpha8_300/residual.safetensors'),device='cuda')['residual']; vec=vec/(vec.norm()+1e-8)
 text='a a a'; seed=29; base,bl=run(model,state,text,vec,set(),0.0,seed); zero,zl=run(model,state,text,vec,set(),1.0,seed); active,al=run(model,state,text,vec,{3,4},1.0,seed); rnd=torch.randn_like(vec); rnd=rnd/(rnd.norm()+1e-8); random_audio,rl=run(model,state,text,rnd,{3,4},1.0,seed)
 def stats(name,a,l):
  sf.write(OUT/f'{name}.wav',a.numpy(),model.sample_rate,subtype='PCM_16'); return {'name':name,'samples':int(a.numel()),'duration_s':float(a.numel()/model.sample_rate),'latent_frames':int(l.shape[0]),'latent_norm':float(l.norm())}
 n=min(active.numel(),base.numel()); rn=min(random_audio.numel(),base.numel()); diff=(active[:n]-base[:n]).abs(); rdiff=(random_audio[:rn]-base[:rn]).abs(); ln=min(al.shape[0],bl.shape[0]); latdiff=(al[:ln]-bl[:ln]).norm(dim=1) if ln else torch.tensor([])
 result={'status':'COMPLETE','text':text,'seed':seed,'schedule_frames':[3,4],'gain':1.0,'zero_bitwise_equal':bool(torch.equal(base,zero)),'base_latent_frames':int(bl.shape[0]),'active_latent_frames':int(al.shape[0]),'active_vs_base_wave_l1':float(diff.mean()),'random_vs_base_wave_l1':float(rdiff.mean()),'active_wave_diff_energy_first_0p4s':float(diff[:int(.4*model.sample_rate)].pow(2).mean()),'active_wave_diff_energy_after_0p4s':float(diff[int(.4*model.sample_rate):].pow(2).mean()),'latent_diff_by_frame':latdiff.tolist(),'runs':[stats('baseline',base,bl),stats('zero',zero,zl),stats('oracle_active',active,al),stats('random_active',random_audio,rl)],'interpretation':'Causal oracle-path feasibility only; an active state is not a phonetic correctness result.'}
 (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
