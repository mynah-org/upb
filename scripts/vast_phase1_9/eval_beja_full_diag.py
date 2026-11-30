#!/usr/bin/env python3
"""Free-running matched probe for the disposable Beja full-model diagnostic."""
import json, os, sys
from pathlib import Path
import safetensors.torch, soundfile as sf, torch
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts import TTSModel
ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; DATA=ROOT/'datasets/doreco_beja_quantity'; OUT=Path(os.environ.get('UPB_EVAL_OUT', str(ROOT/'artifacts/phase6_full_diag_eval'))); VOICE=None; CHECKPOINT=Path(os.environ.get('UPB_CHECKPOINT', str(ROOT/'artifacts/phase6_full_diag/mixed23_beja_full_100.safetensors')))
CASES=[('short_front','b a b'),('long_front','b aː b'),('short_stop','t a t'),('long_stop','t aː t'),('short_nasal','m a m'),('long_nasal','m aː m')]
def gen(model,state,text,seed,path):
 torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); x=model.generate_audio(state,text,frames_after_eos=3,copy_state=True).detach().float().cpu().reshape(-1); sf.write(path,x.numpy(),model.sample_rate,subtype='PCM_16'); return x
def main():
 OUT.mkdir(parents=True,exist_ok=True); rows=[json.loads(x) for x in (DATA/'metadata.jsonl').read_text().splitlines() if json.loads(x)['split']=='test']; voice=rows[0]['audio']; os.chdir(MODEL); base=TTSModel.load_model(config='model.yaml').to('cuda').eval(); adapted=TTSModel.load_model(config='model.yaml').to('cuda').eval(); state=safetensors.torch.load_file(str(CHECKPOINT),device='cuda'); missing,unexpected=adapted.load_state_dict(state,strict=False); adapted_state=adapted.get_state_for_audio_prompt(voice); base_state=base.get_state_for_audio_prompt(voice); records=[]
 for cid,text in CASES:
  for seed in (11,29):
   bp=OUT/f'base_{cid}_s{seed}.wav'; ap=OUT/f'adapted_{cid}_s{seed}.wav'; bx=gen(base,base_state,text,seed,bp); ax=gen(adapted,adapted_state,text,seed,ap); records.append({'case':cid,'ipa':text,'seed':seed,'base_duration_s':len(bx)/base.sample_rate,'adapted_duration_s':len(ax)/adapted.sample_rate,'delta_s':(len(ax)-len(bx))/base.sample_rate,'base_path':str(bp),'adapted_path':str(ap)})
 result={'status':'COMPLETE','voice':voice,'checkpoint':str(CHECKPOINT),'cases':records,'load_missing':missing,'load_unexpected':unexpected,'interpretation':'Free-running matched exploratory output; duration changes are not phonetic correctness.'}; (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
