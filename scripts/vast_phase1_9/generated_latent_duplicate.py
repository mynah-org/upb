#!/usr/bin/env python3
"""Diagnostic: duplicate one causal generated latent at a text-derived index.

This tests whether the free-running trajectory has a local codec control
ceiling. It is an oracle/post-generation diagnostic, not a deployable phone
aligner or a promotion metric.
"""
import os, sys
from pathlib import Path
import soundfile as sf
import torch
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts import TTSModel
from pocket_tts.modules.stateful_module import init_states
ROOT=Path('/root/upb-remote'); OUT=Path(os.environ.get('UPB_DUP_OUT',str(ROOT/'artifacts/phase8_generated_latent_duplicate'))); OUT.mkdir(parents=True,exist_ok=True)
VOICE=ROOT/'voices/alba-mackenna/casual.wav'; MODEL=ROOT/'hf_v3'; SR=24000
def run(m,state,text,seed):
    base=m.flow_lm.flow_net; orig=m._run_flow_lm_and_increment_step; ls=[]
    @torch.no_grad()
    def hook(*args,**kwargs):
        out=orig(*args,**kwargs)
        bb=kwargs.get('backbone_input_latents'); tt=kwargs.get('text_tokens'); ac=kwargs.get('audio_conditioning')
        isgen=bb is not None and bb.shape[1]==1 and (tt is None or tt.shape[1]==0) and (ac is None or ac.shape[1]==0)
        if isgen: ls.append(out[0].detach().float().cpu())
        return out
    m._run_flow_lm_and_increment_step=hook
    try:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        w=m.generate_audio(state,text,frames_after_eos=3,copy_state=True).detach().float().cpu().reshape(-1)
        z=torch.cat(ls,dim=1) if ls else torch.empty(1,0,32)
        return w,z
    finally: m._run_flow_lm_and_increment_step=orig
def decode(m,z):
    steps=int(m.mimi.encoder_frame_rate/m.mimi.frame_rate); st=init_states(m.mimi,1,z.shape[1]*steps+256)
    z=z.to(m.device)
    return m.mimi.decode_from_latent(z*m.flow_lm.emb_std+m.flow_lm.emb_mean,st).detach().float().cpu().reshape(-1)
with torch.no_grad():
 os.chdir(MODEL); m=TTSModel.load_model(config='model.yaml').cuda().eval(); st=m.get_state_for_audio_prompt(str(VOICE))
 for cid,ph in [('short','a'),('long','aː')]:
  text=f'b {ph} b'
  for seed in (11,29):
   w,z=run(m,st,text,seed); base=decode(m,z)
   # Early target-position diagnostic; actual phone progress is not assumed.
   ix=min(4,max(1,z.shape[1]-2)); zd=torch.cat([z[:,:ix+1],z[:,ix:ix+1],z[:,ix+1:]],1); dup=decode(m,zd)
   sf.write(OUT/f'base_{cid}_s{seed}.wav',base.numpy(),SR,subtype='PCM_16'); sf.write(OUT/f'duplicate_{cid}_s{seed}.wav',dup.numpy(),SR,subtype='PCM_16')
   print(cid,seed,'frames',z.shape[1],'insert',ix,'dur',len(base)/SR,len(dup)/SR)
