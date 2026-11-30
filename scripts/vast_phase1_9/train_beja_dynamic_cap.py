#!/usr/bin/env python3
"""Train a per-latent-frame quantity capability at the flow conditioning path."""
import json, os, random, sys, time
from functools import partial
from pathlib import Path
import safetensors.torch, soundfile as sf, torch
import torch.nn.functional as F
from torch import nn
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts.data.audio_utils import convert_audio
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models
ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; DATA=ROOT/'datasets/doreco_beja_quantity'; OUT=ROOT/'artifacts/phase6_dynamic_cap'; SR=24000; FPS=12.5
def wav(p):
 x,sr=sf.read(p,dtype='float32'); x=x.mean(1) if x.ndim==2 else x; return convert_audio(torch.from_numpy(x)[None,:],sr,SR,1).clamp(-1,1)
def cache(mimi,tok,rows,dev):
 out=[]; prompts={r['speaker']:[p for p in rows if p['speaker']==r['speaker'] and p['id']!=r['id']] for r in rows}
 with torch.no_grad():
  for r in rows:
   if not any(t['type']=='long' for t in r['targets']) or not prompts[r['speaker']]: continue
   lat=mimi.encode_to_latent(wav(r['audio'])[None].to(dev)).float().cpu(); voice=mimi.encode_to_latent(wav(prompts[r['speaker']][0]['audio'])[:,:int(1.5*SR)][None].to(dev)).float().cpu(); lm=torch.zeros(lat.shape[1]); sm=torch.zeros(lat.shape[1])
   for t in r['targets']:
    lo=max(0,int(float(t['start_s'])*FPS)-1); hi=min(lat.shape[1],int(float(t['end_s'])*FPS)+2); (lm if t['type']=='long' else sm)[lo:hi]=1
   out.append({'row':r,'lat':lat,'voice':voice,'tokens':torch.tensor(tok.encode(r['ipa']),dtype=torch.long),'long_mask':lm,'short_mask':sm,'prompt_id':prompts[r['speaker']][0]['id']})
 return out
def main():
 OUT.mkdir(parents=True,exist_ok=True); rows=[json.loads(x) for x in (DATA/'metadata.jsonl').read_text().splitlines()]; os.chdir(MODEL); dev=torch.device('cuda'); args=TrainArgs(model_config='model.yaml',start_from_pretrained=True,run_dir=Path('/tmp/upb-p6-dynamic'),batch_size=1,grad_accum_steps=1,max_steps=300,compile=False,text_dropout=0.0,voice_dropout=0.0,stats_ema_steps=0,flow=FlowArgs(type='lsd'),optim=OptimArgs(type='adamw'),sample_sentences=[]); model,mimi,_=build_models(args); model,mimi=model.to(dev),mimi.to(dev); model.train(); mimi.eval(); ex=cache(mimi,model.flow_lm.conditioner.tokenizer,[r for r in rows if r['split']=='train'],dev); random.Random(20261129).shuffle(ex); ex=ex[:80];
 for p in model.parameters(): p.requires_grad_(False)
 cap=nn.Parameter(torch.zeros(model.flow_lm.dim,device=dev)); opt=torch.optim.AdamW([cap],lr=2e-4,betas=(.9,.95),weight_decay=0); rng=random.Random(11); logs=[]; t0=time.time()
 for step in range(300):
  a=ex[rng.randrange(len(ex))]; lat=a['lat'].to(dev); voice=a['voice'].to(dev); tokens=[a['tokens'].to(dev)]; valid=torch.ones(lat.shape[:2],dtype=torch.bool,device=dev); opt.zero_grad(set_to_none=True); norm=(lat-model.flow_lm.emb_mean)/model.flow_lm.emb_std; z=model.backbone_z(model.flow_lm,norm,tokens,voice,torch.tensor([voice.shape[1]],device=dev),cfg_dropout=True); long=a['long_mask'].to(dev)[None,:,None]; zc=z+long*cap[None,None,:]; values,_,_=model.flow.loss(partial(model.flow_lm.flow_net,zc[valid]),torch.randn_like(norm[valid]),norm[valid]); w=1+7*a['long_mask'].to(dev); flow=(values*w.unsqueeze(0)[valid]).sum()/w.unsqueeze(0)[valid].sum().clamp(min=1); is_eos=~valid; is_eos[:,0]=False; shifted=torch.cat([valid[:,:1],valid[:,:-1]],1); eos=model.flow_lm.out_eos(z).squeeze(-1); eosloss=((is_eos*F.softplus(-eos)+~is_eos*F.softplus(eos))*shifted).sum()/shifted.sum().clamp(min=1); loss=flow+model.args.eos_loss_weight*eosloss; loss.backward(); gn=float(cap.grad.norm()); opt.step()
  if step<3 or (step+1)%50==0: logs.append({'step':step+1,'loss':float(loss.detach()),'flow_loss':float(flow.detach()),'eos_loss':float(eosloss.detach()),'grad_norm':gn,'cap_norm':float(cap.detach().norm()),'long_frames':int(a['long_mask'].sum()),'short_frames':int(a['short_mask'].sum()),'row_id':a['row']['id']})
 pack=OUT/'long_cap_flow_condition_300'; pack.mkdir(parents=True,exist_ok=True); safetensors.torch.save_file({'cap_long':cap.detach().cpu()},str(pack/'capability.safetensors')); result={'status':'COMPLETE','steps':300,'cached_examples':len(ex),'trainable_parameters':int(cap.numel()),'injection':'per-frame long-phone residual added to transformer output before flow_net','elapsed_update_s':time.time()-t0,'peak_cuda_gib':torch.cuda.max_memory_allocated()/1024**3,'logs':logs,'caveat':'Oracle/controller diagnostic; inference-time activation must be supplied by a causal controller, not DoReCo timestamps.'}; (pack/'metrics.json').write_text(json.dumps(result,indent=2)+'\n'); (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
