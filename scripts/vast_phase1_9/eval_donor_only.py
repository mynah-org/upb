#!/usr/bin/env python3
"""Apply a Spanish-only residual to Italian without a target-language gate."""
from __future__ import annotations
import json,os,sys
from pathlib import Path
import safetensors.torch,scipy.io.wavfile,torch
sys.path.insert(0,"/root/upb-pocket-tts");sys.path.insert(0,"/root/upb-remote/.work/upb-remote")
from pocket_tts import TTSModel
from pocket_tts.models.text_chunking import prepare_text_prompt
ROOT=Path("/root/upb-remote");MODEL_DIR=ROOT/"hf_v3";OUT=ROOT/"artifacts/donor_only";VOICE=ROOT/"voices/alba-mackenna/casual.wav"
CASES=[("a_r","aˈra"),("a_tap","aˈɾa"),("italian_r","ˈkaro"),("italian_context","iˈrato")]
def msk(m,text):
 p,_=prepare_text_prompt(text,m.pad_with_spaces_for_short_inputs,m.remove_semicolons,m.append_terminal_punctuation,m.capitalize_first_letter,m.replace_characters);e=m.flow_lm.conditioner.tokenizer.tokenizer.encode(p);z=torch.zeros(len(e.ids),dtype=torch.bool);sp=[(i,i+1) for i,c in enumerate(p) if c=="r"]
 for j,(a,b) in enumerate(e.offsets):z[j]=any(a<y and b>x for x,y in sp)
 return z
def gen(m,s,text,resid,seed,path=None):
 c=m.flow_lm.conditioner;o=c.forward;mask=msk(m,text)
 def f(t):
  y=o(t)
  return y if resid is None or y.shape[1]==0 else y+mask.to(y.device,y.dtype)[None,:,None]*resid.to(y)[None,None,:]
 c.forward=f
 try:
  torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);x=m.generate_audio(s,text,frames_after_eos=3,copy_state=True).detach().float().cpu().reshape(-1)
  if path:scipy.io.wavfile.write(str(path),m.sample_rate,x.numpy())
  return x
 finally:c.forward=o
def main():
 OUT.mkdir(parents=True,exist_ok=True);os.chdir(MODEL_DIR);m=TTSModel.load_model(config="model.yaml").to("cuda").eval();s=m.get_state_for_audio_prompt(str(VOICE));r=safetensors.torch.load_file(str(ROOT/"artifacts/phase3_sweep/es_independent_lr2e4_1000/residual.safetensors"))["residual"].cuda();rows=[]
 for cid,text in CASES:
  for seed in (11,29):
   b=gen(m,s,text,None,seed);x=gen(m,s,text,r,seed,OUT/f"{cid}_s{seed}_donor.wav");n=min(len(b),len(x));rows.append({"case":cid,"ipa":text,"seed":seed,"duration_s":len(x)/m.sample_rate,"baseline_duration_s":len(b)/m.sample_rate,"mean_abs_diff":float((x[:n]-b[:n]).abs().mean()),"max_abs_diff":float((x[:n]-b[:n]).abs().max()),"exact_equal":bool(torch.equal(x,b))})
 (OUT/"results.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n");print(json.dumps(rows,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
