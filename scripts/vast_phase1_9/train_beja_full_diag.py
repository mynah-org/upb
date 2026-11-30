#!/usr/bin/env python3
"""Bounded disposable full-model learnability ceiling on Beja quantity."""
import json, os, random, sys, time
from functools import partial
from pathlib import Path
import safetensors.torch, soundfile as sf, torch
import torch.nn.functional as F
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts.data.audio_utils import convert_audio
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models
ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; DATA=ROOT/'datasets/doreco_beja_quantity'; OUT=ROOT/'artifacts/phase6_full_diag'; SR=24000; FPS=12.5
def audio(path):
 x,sr=sf.read(path,dtype='float32'); x=x.mean(1) if x.ndim==2 else x; return convert_audio(torch.from_numpy(x)[None,:],sr,SR,1).clamp(-1,1)
def cache(mimi,tok,rows,dev):
 out=[]; prompts={r['speaker']:[p for p in rows if p['speaker']==r['speaker'] and p['id']!=r['id']] for r in rows}
 with torch.no_grad():
  for r in rows:
   if not any(t['type']=='long' for t in r['targets']) or not prompts[r['speaker']]: continue
   lat=mimi.encode_to_latent(audio(r['audio'])[None].to(dev)).float().cpu(); voice=mimi.encode_to_latent(audio(prompts[r['speaker']][0]['audio'])[:,:int(1.5*SR)][None].to(dev)).float().cpu(); fm=torch.zeros(lat.shape[1])
   for t in r['targets']:
    lo=max(0,int(float(t['start_s'])*FPS)-1); hi=min(lat.shape[1],int(float(t['end_s'])*FPS)+2); fm[lo:hi]=1
   out.append({'row':r,'lat':lat,'voice':voice,'tokens':torch.tensor(tok.encode(r['ipa']),dtype=torch.long),'frame_mask':fm,'prompt_id':prompts[r['speaker']][0]['id']})
 return out
def loss_once(model,ex,dev,seed,weighted=True):
 torch.manual_seed(seed); lat=ex['lat'].to(dev); voice=ex['voice'].to(dev); tokens=[ex['tokens'].to(dev)]; valid=torch.ones(lat.shape[:2],dtype=torch.bool,device=dev); norm=(lat-model.flow_lm.emb_mean)/model.flow_lm.emb_std; z=model.backbone_z(model.flow_lm,norm,tokens,voice,torch.tensor([voice.shape[1]],device=dev),cfg_dropout=False); values,_,_=model.flow.loss(partial(model.flow_lm.flow_net,z[valid]),torch.randn_like(norm[valid]),norm[valid]); w=1+7*ex['frame_mask'].to(dev) if weighted else torch.ones_like(ex['frame_mask']).to(dev); flow=(values*w.unsqueeze(0)[valid]).sum()/w.unsqueeze(0)[valid].sum().clamp(min=1); is_eos=~valid; is_eos[:,0]=False; shifted=torch.cat([valid[:,:1],valid[:,:-1]],1); eos=model.flow_lm.out_eos(z).squeeze(-1); eosloss=((is_eos*F.softplus(-eos)+~is_eos*F.softplus(eos))*shifted).sum()/shifted.sum().clamp(min=1); return float(flow.detach()),float(eosloss.detach())
def eval_set(model,examples,dev,tag):
 model.eval(); vals=[loss_once(model,e,dev,7000+i,weighted=False) for i,e in enumerate(examples)]; return {'tag':tag,'n':len(vals),'flow_mean':sum(x[0] for x in vals)/len(vals),'eos_mean':sum(x[1] for x in vals)/len(vals)}
def main():
 OUT.mkdir(parents=True,exist_ok=True); rows=[json.loads(x) for x in (DATA/'metadata.jsonl').read_text().splitlines()]; tr=[r for r in rows if r['split']=='train']; te=[r for r in rows if r['split']=='test']; os.chdir(MODEL); dev=torch.device('cuda'); args=TrainArgs(model_config='model.yaml',start_from_pretrained=True,run_dir=Path('/tmp/upb-p6-full'),batch_size=1,grad_accum_steps=1,max_steps=100,compile=False,text_dropout=0.0,voice_dropout=0.0,stats_ema_steps=0,flow=FlowArgs(type='lsd'),optim=OptimArgs(type='adamw'),sample_sentences=[]); model,mimi,_=build_models(args); model,mimi=model.to(dev),mimi.to(dev); model.eval(); mimi.eval(); tok=model.flow_lm.conditioner.tokenizer; train=cache(mimi,tok,tr,dev); test=cache(mimi,tok,te,dev); random.Random(20261129).shuffle(train); random.Random(20261130).shuffle(test); train=train[:32]; test=test[:32]; before=eval_set(model,train,dev,'before_train'); before_test=eval_set(model,test,dev,'before_test')
 for p in model.parameters(): p.requires_grad_(True)
 for p in mimi.parameters(): p.requires_grad_(False)
 model.train(); opt=torch.optim.AdamW(model.parameters(),lr=1e-5,betas=(.9,.95),weight_decay=0.0); rng=random.Random(11); logs=[]; t0=time.time()
 for step in range(100):
  ex=train[rng.randrange(len(train))]; lat=ex['lat'].to(dev); voice=ex['voice'].to(dev); tokens=[ex['tokens'].to(dev)]; valid=torch.ones(lat.shape[:2],dtype=torch.bool,device=dev); opt.zero_grad(set_to_none=True); norm=(lat-model.flow_lm.emb_mean)/model.flow_lm.emb_std; z=model.backbone_z(model.flow_lm,norm,tokens,voice,torch.tensor([voice.shape[1]],device=dev),cfg_dropout=True); values,_,_=model.flow.loss(partial(model.flow_lm.flow_net,z[valid]),torch.randn_like(norm[valid]),norm[valid]); w=1+7*ex['frame_mask'].to(dev); flow=(values*w.unsqueeze(0)[valid]).sum()/w.unsqueeze(0)[valid].sum().clamp(min=1); is_eos=~valid; is_eos[:,0]=False; shifted=torch.cat([valid[:,:1],valid[:,:-1]],1); eos=model.flow_lm.out_eos(z).squeeze(-1); eosloss=((is_eos*F.softplus(-eos)+~is_eos*F.softplus(eos))*shifted).sum()/shifted.sum().clamp(min=1); loss=flow+model.args.eos_loss_weight*eosloss; loss.backward(); gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)); opt.step();
  if step<3 or (step+1)%25==0: logs.append({'step':step+1,'loss':float(loss.detach()),'flow_loss':float(flow.detach()),'eos_loss':float(eosloss.detach()),'grad_norm_preclip':gn,'row_id':ex['row']['id']})
 after=eval_set(model,train,dev,'after_train'); after_test=eval_set(model,test,dev,'after_test'); ck=OUT/'mixed23_beja_full_100.safetensors'; safetensors.torch.save_model(model,str(ck)); result={'status':'COMPLETE','steps':100,'train_examples':len(train),'test_examples':len(test),'train_speakers':sorted({e['row']['speaker'] for e in train}),'test_speakers':sorted({e['row']['speaker'] for e in test}),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'elapsed_update_s':time.time()-t0,'peak_cuda_gib':torch.cuda.max_memory_allocated()/1024**3,'before_train':before,'before_test':before_test,'after_train':after,'after_test':after_test,'logs':logs,'checkpoint':str(ck),'interpretation':'Disposable full-model teacher-forced learnability ceiling; free-running phonetic promotion still required.'}; (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
