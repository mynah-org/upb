#!/usr/bin/env python3
"""Oracle evaluation of the learned per-frame Beja capability vector."""
import json, os, sys
from pathlib import Path
import safetensors.torch, soundfile as sf, torch
from torch import nn
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts import TTSModel
ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; OUT=ROOT/'artifacts/phase6_dynamic_oracle'; VOICE=ROOT/'voices/alba-mackenna/casual.wav'
class Flow(nn.Module):
 def __init__(self,base,vec,active): super().__init__(); self.base=base; self.vec=vec; self.active=active
 def forward(self,c,*args): return self.base(c+(self.vec[None,:] if self.active[0] else 0),*args)
def run(model,state,text,vec,schedule,seed):
 active=[False]; orig_flow=model.flow_lm.flow_net; model.flow_lm.flow_net=Flow(orig_flow,vec,active).to(model.device); orig_step=model._run_flow_lm_and_increment_step; lat=[]; count={'n':0}
 @torch.no_grad()
 def wrapped(*args,**kw):
  bb=kw.get('backbone_input_latents'); tt=kw.get('text_tokens'); ac=kw.get('audio_conditioning'); isgen=bb is not None and bb.shape[1]==1 and (tt is None or tt.shape[1]==0) and (ac is None or ac.shape[1]==0); active[0]=isgen and count['n'] in schedule; out=orig_step(*args,**kw)
  if isgen: lat.append(out[0].detach().float().cpu().reshape(-1)); count['n']+=1
  active[0]=False; return out
 model._run_flow_lm_and_increment_step=wrapped
 try:
  torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); a=model.generate_audio(state,text,frames_after_eos=3,copy_state=True).detach().float().cpu().reshape(-1); return a,torch.stack(lat)
 finally: model._run_flow_lm_and_increment_step=orig_step; model.flow_lm.flow_net=orig_flow
def main():
 OUT.mkdir(parents=True,exist_ok=True); os.chdir(MODEL); m=TTSModel.load_model(config='model.yaml').to('cuda').eval(); state=m.get_state_for_audio_prompt(str(VOICE)); cap=safetensors.torch.load_file(str(ROOT/'artifacts/phase6_dynamic_cap/long_cap_flow_condition_300/capability.safetensors'),device='cuda')['cap_long']; text='b aː b'; rows=[]
 for seed in (11,29):
  b,bl=run(m,state,text,cap,set(),seed); z,zl=run(m,state,text,cap,set(),seed); a,al=run(m,state,text,cap,{3,4},seed); p=OUT/f'oracle_s{seed}.wav'; sf.write(p,a.numpy(),m.sample_rate,subtype='PCM_16'); n=min(bl.shape[0],al.shape[0]); rows.append({'seed':seed,'base_duration_s':b.numel()/m.sample_rate,'active_duration_s':a.numel()/m.sample_rate,'zero_bitwise':bool(torch.equal(b,z)),'latent_diff_by_frame':(al[:n]-bl[:n]).norm(dim=1).tolist(),'wave_l1':float((a[:min(a.numel(),b.numel())]-b[:min(a.numel(),b.numel())]).abs().mean()),'latent_frames_base':int(bl.shape[0]),'latent_frames_active':int(al.shape[0]),'audio_path':str(p)})
 result={'status':'COMPLETE','text':text,'schedule_frames':[3,4],'cap_norm':float(cap.norm()),'records':rows,'interpretation':'Oracle causal activation only; timestamps are diagnostic and not an inference dependency.'}; (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
