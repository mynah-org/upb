#!/usr/bin/env python3
"""Diagnostic: span residual plus late text-transformer LoRA."""
import json, os, random, sys, time
from functools import partial
from pathlib import Path
import safetensors.torch, torch
import torch.nn.functional as F
from torch import nn
sys.path.insert(0,'/root/upb-remote/.work/upb-remote'); sys.path.insert(0,'/root/upb-pocket-tts')
from train_quantity_lora import cache
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models
ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; DATA=ROOT/'datasets/doreco_quantity/metadata.jsonl'; OUT=ROOT/'artifacts/phase5_quantity_text_lora'; SR=24000
class LoRA(nn.Module):
 def __init__(self,base,rank=4):
  super().__init__(); self.base=base; self.down=nn.Linear(base.in_features,rank,bias=False); self.up=nn.Linear(rank,base.out_features,bias=False); nn.init.normal_(self.down.weight,std=.01); nn.init.zeros_(self.up.weight)
  for p in base.parameters(): p.requires_grad_(False)
 def forward(self,x): return self.base(x)+self.up(self.down(x))
def main():
 OUT.mkdir(parents=True,exist_ok=True); rows=[json.loads(x) for x in DATA.read_text().splitlines()]; train=[r for r in rows if r['split']=='train']; os.chdir(MODEL); dev=torch.device('cuda')
 args=TrainArgs(model_config='model.yaml',start_from_pretrained=True,run_dir=Path('/tmp/upb-p5-text-cache'),batch_size=1,grad_accum_steps=1,max_steps=1,compile=False,flow=FlowArgs(type='lsd'),optim=OptimArgs(type='adamw'),sample_sentences=[])
 model,mimi,_=build_models(args); model,mimi=model.to(dev),mimi.to(dev); model.eval(); mimi.eval(); ex=cache(model,mimi,model.flow_lm.conditioner.tokenizer,train,dev); random.Random(20261129).shuffle(ex); ex=ex[:80]; del model,mimi; torch.cuda.empty_cache()
 args.max_steps=300; args.run_dir=Path('/tmp/upb-p5-text-train'); model,mimi,_=build_models(args); model,mimi=model.to(dev),mimi.to(dev); model.train(); mimi.eval()
 for p in model.parameters(): p.requires_grad_(False)
 lora=LoRA(model.flow_lm.transformer.layers[23].linear2,4).to(dev); model.flow_lm.transformer.layers[23].linear2=lora; residual=nn.Parameter(torch.zeros(model.flow_lm.conditioner.embed.embedding_dim,device=dev)); original=model.flow_lm.conditioner.forward; current=None
 def routed(tokens):
  y=original(tokens)
  if current is None or tokens.shape[1]==0: return y
  m=torch.zeros(y.shape[1],dtype=torch.bool,device=y.device); n=min(m.numel(),current.shape[1]); m[:n]=current[0,:n].to(y.device); return y+m[None,:,None].to(y.dtype)*residual[None,None,:]
 model.flow_lm.conditioner.forward=routed
 params=[*lora.down.parameters(),*lora.up.parameters(),residual]; opt=torch.optim.AdamW(params,lr=2e-4,betas=(.9,.95),weight_decay=0); rng=random.Random(11); logs=[]; t0=time.time()
 for step in range(300):
  a=ex[rng.randrange(len(ex))]; current=a['route'][None]; lat=a['lat'].to(dev); voice=a['voice'].to(dev); tok=[a['tokens'].to(dev)]; valid=torch.ones(lat.shape[:2],dtype=torch.bool,device=dev); opt.zero_grad(set_to_none=True); norm=(lat-model.flow_lm.emb_mean)/model.flow_lm.emb_std; z=model.backbone_z(model.flow_lm,norm,tok,voice,torch.tensor([voice.shape[1]],device=dev),cfg_dropout=True); selz,selt=z[valid],norm[valid]; noise=torch.randn_like(selt); values,_,_=model.flow.loss(partial(model.flow_lm.flow_net,selz),noise,selt); w=1+7*a['frame_mask'].to(dev); flow=(values*w.unsqueeze(0)[valid]).sum()/w.unsqueeze(0)[valid].sum().clamp(min=1); is_eos=~valid; is_eos[:,0]=False; shifted=torch.cat([valid[:,:1],valid[:,:-1]],1); eos=model.flow_lm.out_eos(z).squeeze(-1); eosloss=((is_eos*F.softplus(-eos)+~is_eos*F.softplus(eos))*shifted).sum()/shifted.sum().clamp(min=1); loss=flow+model.args.eos_loss_weight*eosloss; loss.backward(); opt.step()
  if step<3 or (step+1)%50==0: logs.append({'step':step+1,'loss':float(loss.detach()),'flow_loss':float(flow.detach()),'eos_loss':float(eosloss.detach()),'residual_norm':float(residual.detach().norm()),'target_frames':int(a['frame_mask'].sum()),'row_id':a['row']['id']})
 pack=OUT/'span_plus_late_lora_300'; pack.mkdir(parents=True,exist_ok=True); safetensors.torch.save_file({'down.weight':lora.down.weight.detach().cpu(),'up.weight':lora.up.weight.detach().cpu(),'residual':residual.detach().cpu()},str(pack/'adapter.safetensors')); result={'status':'COMPLETE','steps':300,'cached_examples':len(ex),'trainable_parameters':sum(p.numel() for p in params),'injection':'span residual + flow_lm.transformer.layers.23.linear2 LoRA rank4','elapsed_update_s':time.time()-t0,'peak_cuda_gib':torch.cuda.max_memory_allocated()/1024**3,'logs':logs,'caveat':'Diagnostic only; requires free-running evaluation.'}; (pack/'metrics.json').write_text(json.dumps(result,indent=2)+'\n'); (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
