#!/usr/bin/env python3
"""Sweep one-frame duplication over each causal generated latent position."""
import os,sys
from pathlib import Path
import soundfile as sf
import torch
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts import TTSModel
from pocket_tts.modules.stateful_module import init_states
ROOT=Path('/root/upb-remote'); OUT=Path(os.environ.get('UPB_SWEEP_OUT',str(ROOT/'artifacts/phase8_generated_latent_sweep'))); OUT.mkdir(parents=True,exist_ok=True); SR=24000
def run(m,st,text,seed):
 orig=m._run_flow_lm_and_increment_step; ls=[]
 @torch.no_grad()
 def hook(*a,**kw):
  out=orig(*a,**kw); bb=kw.get('backbone_input_latents'); tt=kw.get('text_tokens'); ac=kw.get('audio_conditioning')
  if bb is not None and bb.shape[1]==1 and (tt is None or tt.shape[1]==0) and (ac is None or ac.shape[1]==0): ls.append(out[0].detach().float().cpu())
  return out
 m._run_flow_lm_and_increment_step=hook
 try:
  torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); m.generate_audio(st,text,frames_after_eos=3,copy_state=True); return torch.cat(ls,1)
 finally: m._run_flow_lm_and_increment_step=orig
def dec(m,z):
 z=z.to(m.device); steps=int(m.mimi.encoder_frame_rate/m.mimi.frame_rate); st=init_states(m.mimi,1,z.shape[1]*steps+256)
 return m.mimi.decode_from_latent(z*m.flow_lm.emb_std+m.flow_lm.emb_mean,st).detach().float().cpu().reshape(-1)
with torch.no_grad():
 os.chdir(ROOT/'hf_v3'); m=TTSModel.load_model(config='model.yaml').cuda().eval(); st=m.get_state_for_audio_prompt(str(ROOT/'voices/alba-mackenna/casual.wav'))
 for cid,ph in [('short','a'),('long','aː')]:
  for seed in (11,29):
   z=run(m,st,f'b {ph} b',seed); base=dec(m,z); sf.write(OUT/f'base_{cid}_s{seed}.wav',base.numpy(),SR,subtype='PCM_16')
   for ix in range(1,max(2,z.shape[1]-1)):
    zd=torch.cat([z[:,:ix],z[:,ix:ix+1],z[:,ix:]],1); w=dec(m,zd); sf.write(OUT/f'duplicate_{cid}_s{seed}_f{ix:02d}.wav',w.numpy(),SR,subtype='PCM_16')
   print(cid,seed,'frames',z.shape[1])
