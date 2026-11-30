#!/usr/bin/env python3
"""Small held-out inference probe for factorized V0; exploratory only."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import scipy.io.wavfile
import safetensors.torch
import torch
sys.path.insert(0,"/root/upb-pocket-tts");sys.path.insert(0,"/root/upb-remote/.work/upb-remote")
from pocket_tts import TTSModel
from pocket_tts.models.text_chunking import prepare_text_prompt
from factorized_v0 import FEATURES, feature_tensor
ROOT=Path("/root/upb-remote"); MODEL_DIR=ROOT/"hf_v3"; OUT=ROOT/"artifacts/factorized_eval"; VOICE=ROOT/"voices/alba-mackenna/casual.wav"
CASES=[("es","perro","pˈero"),("es","pero","pˌeɾo"),("es","guitarra","ɡitˈara"),("es","cara","ˈkaɾa"),("it","r_carrier","aˈra"),("it","tap_carrier","aˈɾa")]
def feat_for(model,text,lang):
 prepared,_=prepare_text_prompt(text,model.pad_with_spaces_for_short_inputs,model.remove_semicolons,model.append_terminal_punctuation,model.capitalize_first_letter,model.replace_characters)
 row={"language":lang};return feature_tensor(model.flow_lm.conditioner.tokenizer,prepared,row)
def gen(model,state,text,lang,W,seed,path=None):
 cond=model.flow_lm.conditioner;orig=cond.forward;feat=feat_for(model,text,lang)
 def routed(tokens):
  y=orig(tokens)
  if W is None or y.shape[1]==0:return y
  return y+feat.to(y.device,y.dtype)[None]@W.to(y).T
 cond.forward=routed
 try:
  torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);x=model.generate_audio(state,text,frames_after_eos=3,copy_state=True).detach().float().cpu().reshape(-1)
  if path:scipy.io.wavfile.write(str(path),model.sample_rate,x.numpy())
  return x
 finally:cond.forward=orig
def main():
 OUT.mkdir(parents=True,exist_ok=True);os.chdir(MODEL_DIR);m=TTSModel.load_model(config="model.yaml").to("cuda").eval();s=m.get_state_for_audio_prompt(str(VOICE));W=safetensors.torch.load_file(str(ROOT/"artifacts/factorized_v0/feature_projection_300/factorized.safetensors"))["projection_weight"].cuda();rows=[]
 for lang,cid,text in CASES:
  for seed in (11,29):
   b=gen(m,s,text,lang,None,seed);x=gen(m,s,text,lang,W,seed,OUT/f"{cid}_s{seed}_factorized.wav");n=min(len(b),len(x));rows.append({"language":lang,"case":cid,"ipa":text,"seed":seed,"duration_s":len(x)/m.sample_rate,"baseline_duration_s":len(b)/m.sample_rate,"mean_abs_diff":float((x[:n]-b[:n]).abs().mean()),"max_abs_diff":float((x[:n]-b[:n]).abs().max()),"exact_equal":bool(torch.equal(x,b))})
 (OUT/"results.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n");print(json.dumps(rows,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
