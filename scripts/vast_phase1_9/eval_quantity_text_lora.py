#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
import soundfile as sf, safetensors.torch, torch
from torch import nn
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts import TTSModel
from allosaurus.app import read_recognizer
ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; OUT=ROOT/'artifacts/phase5_quantity_eval'; VOICE=ROOT/'voices/alba-mackenna/casual.wav'; CASES=[('front','a iː a'),('front_short','a ɪ a'),('stop','t iː t'),('stop_short','t ɪ t'),('sibilant','s iː s'),('sibilant_short','s ɪ s')]
class LoRA(nn.Module):
 def __init__(self,base,rank=4): super().__init__(); self.base=base; self.down=nn.Linear(base.in_features,rank,bias=False); self.up=nn.Linear(rank,base.out_features,bias=False)
 def forward(self,x): return self.base(x)+self.up(self.down(x))
def route(tok,text):
 spans=[]; st=0
 while True:
  p=text.find('iː',st)
  if p<0: break
  spans.append((p,p+2)); st=p+2
 enc=tok.tokenizer.encode(text); return torch.tensor([any(a<e and b>s for s,e in spans) for a,b in enc.offsets],dtype=torch.bool,device='cuda')
def main():
 os.chdir(MODEL); model=TTSModel.load_model(config='model.yaml').to('cuda').eval(); l=LoRA(model.flow_lm.transformer.layers[23].linear2,4).to('cuda'); state=safetensors.torch.load_file(str(ROOT/'artifacts/phase5_quantity_text_lora/span_plus_late_lora_300/adapter.safetensors'),device='cuda'); l.down.weight.data.copy_(state['down.weight']); l.up.weight.data.copy_(state['up.weight']); model.flow_lm.transformer.layers[23].linear2=l; res=state['residual']; c=model.flow_lm.conditioner; original=c.forward; voice=model.get_state_for_audio_prompt(str(VOICE)); rec=read_recognizer(); records=[]
 for cid,text in CASES:
  rr=route(c.tokenizer,text)
  def routed(tokens):
   y=original(tokens); m=torch.zeros(y.shape[1],dtype=torch.bool,device=y.device); n=min(m.numel(),rr.numel()); m[:n]=rr[:n]; return y+m[None,:,None].to(y.dtype)*res.to(y.device,y.dtype)[None,None,:]
  c.forward=routed
  for seed in (11,29):
   torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); x=model.generate_audio(voice,text,frames_after_eos=3,copy_state=True).detach().float().cpu().reshape(-1); path=OUT/f'text_lora_{cid}_s{seed}.wav'; sf.write(path,x.numpy(),model.sample_rate,subtype='PCM_16'); item={'pack':'text_lora','case':cid,'ipa':text,'seed':seed,'duration_s':len(x)/model.sample_rate,'samples':len(x)}
   try: item['allosaurus_timestamp']=rec.recognize(str(path),lang_id='eng',timestamp=True); item['allosaurus_status']='OK'
   except Exception as e: item['allosaurus_status']='FAIL'; item['allosaurus_error']=f'{type(e).__name__}: {e}'
   records.append(item)
  c.forward=original
 (OUT/'text_lora_results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(records,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
