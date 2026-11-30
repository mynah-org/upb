#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
import soundfile as sf
import safetensors.torch
import torch
from torch import nn
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts import TTSModel
from allosaurus.app import read_recognizer
ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; OUT=ROOT/'artifacts/phase5_quantity_eval'; VOICE=ROOT/'voices/alba-mackenna/casual.wav'; CASES=[('front','a iː a'),('front_short','a ɪ a'),('stop','t iː t'),('stop_short','t ɪ t'),('sibilant','s iː s'),('sibilant_short','s ɪ s')]
class LoRACond(nn.Module):
 def __init__(self,base,rank=8):
  super().__init__(); self.base=base; self.down=nn.Linear(base.in_features,rank,bias=False); self.up=nn.Linear(rank,base.out_features,bias=False)
  for p in self.base.parameters(): p.requires_grad_(False)
 def forward(self,x): return self.base(x)+self.up(self.down(x))
def main():
 os.chdir(MODEL); model=TTSModel.load_model(config='model.yaml').to('cuda').eval(); base=model.flow_lm.flow_net.cond_embed; lora=LoRACond(base,8).to('cuda'); state=safetensors.torch.load_file(str(ROOT/'artifacts/phase5_quantity_lora/lora_cond_rank8_alpha8_300/adapter.safetensors'),device='cuda'); lora.down.weight.data.copy_(state['down.weight']); lora.up.weight.data.copy_(state['up.weight']); model.flow_lm.flow_net.cond_embed=lora; voice=model.get_state_for_audio_prompt(str(VOICE)); rec=read_recognizer(); records=[]
 for cid,text in CASES:
  for seed in (11,29):
   torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); x=model.generate_audio(voice,text,frames_after_eos=3,copy_state=True).detach().float().cpu().reshape(-1); path=OUT/f'lora_{cid}_s{seed}.wav'; sf.write(path,x.numpy(),model.sample_rate,subtype='PCM_16'); item={'pack':'lora','case':cid,'ipa':text,'seed':seed,'duration_s':len(x)/model.sample_rate,'samples':len(x)}
   try: item['allosaurus_timestamp']=rec.recognize(str(path),lang_id='eng',timestamp=True); item['allosaurus_status']='OK'
   except Exception as e: item['allosaurus_status']='FAIL'; item['allosaurus_error']=f'{type(e).__name__}: {e}'
   records.append(item)
 (OUT/'lora_results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(records,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
