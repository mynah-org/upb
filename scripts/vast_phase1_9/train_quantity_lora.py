#!/usr/bin/env python3
"""Bounded higher-capacity diagnostic at the flow conditioning projection."""
import json, os, random, sys, time
from functools import partial
from pathlib import Path
import safetensors.torch
import soundfile as sf
import torch
import torch.nn.functional as F
from torch import nn
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts.data.audio_utils import convert_audio
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models

ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; DATA=ROOT/'datasets/doreco_quantity/metadata.jsonl'; OUT=ROOT/'artifacts/phase5_quantity_lora'; SR=24000; FPS=12.5
def wav(path):
    x,sr=sf.read(path,dtype='float32'); x=x.mean(1) if x.ndim==2 else x
    return convert_audio(torch.from_numpy(x)[None,:],sr,SR,1).clamp(-1,1)
def route(tok,text):
    spans=[]; st=0
    while True:
        p=text.find('iː',st)
        if p<0: break
        spans.append((p,p+2)); st=p+2
    enc=tok.tokenizer.encode(text)
    return torch.tensor([any(a<e and b>s for s,e in spans) for a,b in enc.offsets],dtype=torch.bool)
class LoRACond(nn.Module):
    def __init__(self,base,rank=8):
        super().__init__(); self.base=base; self.down=nn.Linear(base.in_features,rank,bias=False); self.up=nn.Linear(rank,base.out_features,bias=False)
        nn.init.normal_(self.down.weight,std=0.01); nn.init.zeros_(self.up.weight)
        for p in self.base.parameters(): p.requires_grad_(False)
    def forward(self,x): return self.base(x)+self.up(self.down(x))
def cache(model,mimi,tok,rows,dev):
    out=[]; prompts={r['speaker']:[p for p in rows if p['speaker']==r['speaker'] and p['id']!=r['id']] for r in rows}
    with torch.no_grad():
      for r in rows:
        targets=[t for t in r['targets'] if t['type']=='long']; others=prompts[r['speaker']]
        if not targets or not others: continue
        lat=mimi.encode_to_latent(wav(r['audio'])[None].to(dev)).float().cpu(); voice=mimi.encode_to_latent(wav(others[0]['audio'])[:,:int(1.5*SR)][None].to(dev)).float().cpu()
        fm=torch.zeros(lat.shape[1]);
        for t in targets:
          lo=max(0,int(float(t['start_s'])*FPS)-1); hi=min(lat.shape[1],int(float(t['end_s'])*FPS)+2); fm[lo:hi]=1
        rt=route(tok,r['ipa'])
        if rt.any() and fm.any(): out.append({'row':r,'lat':lat,'voice':voice,'tokens':torch.tensor(tok.encode(r['ipa']),dtype=torch.long),'route':rt,'frame_mask':fm,'prompt_id':others[0]['id']})
    return out
def main():
    OUT.mkdir(parents=True,exist_ok=True); rows=[json.loads(x) for x in DATA.read_text().splitlines()]; train=[r for r in rows if r['split']=='train']; os.chdir(MODEL)
    args=TrainArgs(model_config='model.yaml',start_from_pretrained=True,run_dir=Path('/tmp/upb-p5-lora-cache'),batch_size=1,grad_accum_steps=1,max_steps=1,compile=False,flow=FlowArgs(type='lsd'),optim=OptimArgs(type='adamw'),sample_sentences=[])
    model,mimi,_=build_models(args); dev=torch.device('cuda'); model,mimi=model.to(dev),mimi.to(dev); model.eval(); mimi.eval(); ex=cache(model,mimi,model.flow_lm.conditioner.tokenizer,train,dev); random.Random(20261129).shuffle(ex); ex=ex[:80]; del model,mimi; torch.cuda.empty_cache()
    args=TrainArgs(model_config='model.yaml',start_from_pretrained=True,run_dir=Path('/tmp/upb-p5-lora-train'),batch_size=1,grad_accum_steps=1,max_steps=300,compile=False,flow=FlowArgs(type='lsd'),optim=OptimArgs(type='adamw'),sample_sentences=[])
    model,mimi,_=build_models(args); model,mimi=model.to(dev),mimi.to(dev); model.train(); mimi.eval()
    for p in model.parameters(): p.requires_grad_(False)
    base=model.flow_lm.flow_net.cond_embed; lora=LoRACond(base,8).to(dev); model.flow_lm.flow_net.cond_embed=lora
    opt=torch.optim.AdamW([*lora.down.parameters(),*lora.up.parameters()],lr=2e-4,betas=(0.9,0.95),weight_decay=0.0); rng=random.Random(11); logs=[]; t0=time.time()
    for step in range(300):
      zex=ex[rng.randrange(len(ex))]; lat=zex['lat'].to(dev); voice=zex['voice'].to(dev); tok=[zex['tokens'].to(dev)]; valid=torch.ones(lat.shape[:2],dtype=torch.bool,device=dev); opt.zero_grad(set_to_none=True)
      norm=(lat-model.flow_lm.emb_mean)/model.flow_lm.emb_std; z=model.backbone_z(model.flow_lm,norm,tok,voice,torch.tensor([voice.shape[1]],device=dev),cfg_dropout=True); selz,selt=z[valid],norm[valid]; noise=torch.randn_like(selt); values,_,_=model.flow.loss(partial(model.flow_lm.flow_net,selz),noise,selt); w=1+7*zex['frame_mask'].to(dev); flow=(values*w.unsqueeze(0)[valid]).sum()/w.unsqueeze(0)[valid].sum().clamp(min=1); is_eos=~valid; is_eos[:,0]=False; shifted=torch.cat([valid[:,:1],valid[:,:-1]],1); eos=model.flow_lm.out_eos(z).squeeze(-1); eosloss=((is_eos*F.softplus(-eos)+~is_eos*F.softplus(eos))*shifted).sum()/shifted.sum().clamp(min=1); loss=flow+model.args.eos_loss_weight*eosloss; loss.backward(); gn=float(torch.sqrt(sum((p.grad.detach()**2).sum() for p in lora.parameters() if p.grad is not None))); opt.step()
      if step<3 or (step+1)%50==0: logs.append({'step':step+1,'loss':float(loss.detach()),'flow_loss':float(flow.detach()),'eos_loss':float(eosloss.detach()),'grad_norm':gn,'adapter_norm':float(torch.sqrt(sum((p.detach()**2).sum() for p in lora.parameters()))),'target_frames':int(zex['frame_mask'].sum()),'row_id':zex['row']['id']})
    pack=OUT/'lora_cond_rank8_alpha8_300'; pack.mkdir(parents=True,exist_ok=True); safetensors.torch.save_file({'down.weight':lora.down.weight.detach().cpu(),'up.weight':lora.up.weight.detach().cpu()},str(pack/'adapter.safetensors')); result={'status':'COMPLETE','steps':300,'cached_examples':len(ex),'trainable_parameters':sum(p.numel() for p in lora.parameters() if p.requires_grad),'injection':'flow_lm.flow_net.cond_embed LoRA rank 8','elapsed_update_s':time.time()-t0,'peak_cuda_gib':torch.cuda.max_memory_allocated()/1024**3,'logs':logs,'caveat':'Diagnostic higher-capacity adapter; no promotion from teacher-forced loss alone.'}; (pack/'metrics.json').write_text(json.dumps(result,indent=2)+'\n'); (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
