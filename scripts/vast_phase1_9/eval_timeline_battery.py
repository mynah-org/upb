#!/usr/bin/env python3
"""Matched free-running battery for the explicit timeline conditioner.

Uses two prompts, four carrier contexts and four seeds.  Baseline and active
audio are saved separately; no reference phone timestamps enter inference.
"""
import json, os, sys
from pathlib import Path
import safetensors.torch, soundfile as sf, torch
from torch import nn
sys.path.insert(0,'/root/upb-pocket-tts'); sys.path.insert(0,'/root/upb-remote/.work/upb-remote')
from pocket_tts import TTSModel
from training.args import FlowArgs,OptimArgs,TrainArgs
from training.modules.builders import build_models
from train_timeline_conditioner import TimelineConditioner,maps,timeline
from eval_timeline_conditioner import free_run
ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; DATA=Path(os.environ.get('UPB_TIMELINE_DATA',str(ROOT/'datasets/doreco_beja_quantity'))); COND=Path(os.environ.get('UPB_TIMELINE_OUT',str(ROOT/'artifacts/phase8_timeline_conditioner'))); OUT=Path(os.environ.get('UPB_BATTERY_OUT',str(ROOT/'artifacts/phase8_timeline_battery'))); OUT.mkdir(parents=True,exist_ok=True)
SR=24000; contexts=os.environ.get('UPB_BATTERY_CONTEXTS','b,m,t,s').split(','); prompts=os.environ.get('UPB_BATTERY_PROMPTS','casual,announcer').split(','); seeds=[int(x) for x in os.environ.get('UPB_BATTERY_SEEDS','11,29,37,53').split(',')]; gain=float(os.environ.get('UPB_BATTERY_GAIN','0.1')); ck_suffix=os.environ.get('UPB_BATTERY_CK_SUFFIX','800')
os.chdir(MODEL); dev=torch.device('cuda')
args=TrainArgs(model_config='model.yaml',start_from_pretrained=True,run_dir=Path('/tmp/upb-p8-battery'),batch_size=1,grad_accum_steps=1,max_steps=1,compile=False,flow=FlowArgs(type='lsd'),optim=OptimArgs(type='adamw'),sample_sentences=[])
tm,mimi,_=build_models(args); tm,mimi=tm.to(dev).eval(),mimi.to(dev).eval(); rows=[json.loads(x) for x in (DATA/'metadata_fullphones.jsonl').read_text().splitlines()]; atom,base=maps(rows); infer=TTSModel.load_model(config='model.yaml').to(dev).eval(); result={'status':'COMPLETE','gain':gain,'contexts':contexts,'prompts':prompts,'seeds':seeds,'arms':{}}
for factorized,name in ((False,'atomic'),(True,'factorized')):
 arm=TimelineConditioner((len(base) if factorized else len(atom))+2,factorized).to(dev); arm.load_state_dict(safetensors.torch.load_file(str(COND/f'{name}_{ck_suffix}.safetensors'),device='cuda')); arm.eval(); rec=[]
 for prompt in prompts:
  state=infer.get_state_for_audio_prompt(str(ROOT/'voices/alba-mackenna'/f'{prompt}.wav'))
  for ctx in contexts:
   for cid,ph,dur,xs in [('short','a',.28,'a'),('long','aː',.56,'a:')]:
    text=f'{ctx} {ph} {ctx}'; feat=timeline({'phones':[{'xsampa':ctx,'start_s':0,'end_s':.28},{'xsampa':xs,'start_s':.28,'end_s':.28+dur},{'xsampa':ctx,'start_s':.28+dur,'end_s':.70+dur}]},atom,base,32); plan=gain*arm({k:v[None].to(dev) for k,v in feat.items()})*feat['target'][None,:,None].to(dev)
    for seed in seeds:
     torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); bw=infer.generate_audio(state,text,frames_after_eos=3,copy_state=True).detach().float().cpu().reshape(-1); sf.write(OUT/f'baseline_{prompt}_{ctx}_{cid}_s{seed}.wav',bw.numpy(),SR,subtype='PCM_16'); aw,al=free_run(infer,state,text,plan,seed); sf.write(OUT/f'{name}_{prompt}_{ctx}_{cid}_s{seed}.wav',aw.numpy(),SR,subtype='PCM_16'); rec.append({'prompt':prompt,'context':ctx,'case':cid,'seed':seed,'base_duration_s':len(bw)/SR,'active_duration_s':len(aw)/SR,'latent_frames':int(al.shape[0])})
 result['arms'][name]=rec
(OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps({'status':'COMPLETE','records':sum(len(v) for v in result['arms'].values())},indent=2))
