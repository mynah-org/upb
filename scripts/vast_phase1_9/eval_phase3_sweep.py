#!/usr/bin/env python3
"""Evaluate learned-residual amplitudes with matched random-direction controls."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import safetensors.torch
import scipy.io.wavfile
import torch

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts import TTSModel  # noqa: E402
from pocket_tts.models.text_chunking import prepare_text_prompt  # noqa: E402

ROOT=Path("/root/upb-remote"); MODEL_DIR=ROOT/"hf_v3"; OUT=ROOT/"artifacts/phase3_eval"
VOICE=ROOT/"voices/alba-mackenna/casual.wav"
CASES=[("es","perro","pˈero"),("es","pero","pˌeɾo"),("es","guitarra","ɡitˈara"),("es","cara","ˈkaɾa"),("it","r_carrier","aˈra"),("it","tap_carrier","aˈɾa")]
PACKS={
 "es_lr2e4_1000":"artifacts/phase3_sweep/es_independent_lr2e4_1000/residual.safetensors",
 "es_lr1e3_300":"artifacts/phase3_sweep/es_independent_lr1e3_300/residual.safetensors",
 "shared_lr2e4_1000":"artifacts/phase3_sweep/shared_independent_lr2e4_1000/residual.safetensors",
}

def mask(model,text):
    prepared,_=prepare_text_prompt(text,model.pad_with_spaces_for_short_inputs,model.remove_semicolons,model.append_terminal_punctuation,model.capitalize_first_letter,model.replace_characters)
    enc=model.flow_lm.conditioner.tokenizer.tokenizer.encode(prepared); out=torch.zeros(len(enc.ids),dtype=torch.bool)
    spans=[(i,i+1) for i,c in enumerate(prepared) if c=="r"]
    for j,(a,b) in enumerate(enc.offsets): out[j]=any(a<e and b>s for s,e in spans)
    return out

def gen(model,state,text,resid,seed,path=None):
    cond=model.flow_lm.conditioner; original=cond.forward; m=mask(model,text)
    def routed(tokens):
        y=original(tokens)
        if resid is None or y.shape[1]==0:return y
        if y.shape[1]!=m.numel():raise RuntimeError((y.shape,m.numel()))
        return y+m.to(y.device,y.dtype)[None,:,None]*resid.to(y)[None,None,:]
    cond.forward=routed
    try:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed); x=model.generate_audio(state,text,frames_after_eos=3,copy_state=True).detach().float().cpu().reshape(-1)
        if path:scipy.io.wavfile.write(str(path),model.sample_rate,x.numpy())
        return x
    finally:cond.forward=original

def main():
    OUT.mkdir(parents=True,exist_ok=True);os.chdir(MODEL_DIR);model=TTSModel.load_model(config="model.yaml").to("cuda").eval();state=model.get_state_for_audio_prompt(str(VOICE))
    packs={k:safetensors.torch.load_file(str(ROOT/v))["residual"].cuda() for k,v in PACKS.items()}
    records=[]
    for lang,cid,text in CASES:
        for seed in (11,29):
            base=gen(model,state,text,None,seed)
            for name,resid in packs.items():
                g=torch.Generator(device=resid.device).manual_seed(20261129+len(name)); rnd=torch.randn(resid.shape,device=resid.device,generator=g); rnd=rnd/rnd.norm().clamp_min(1e-8)*resid.norm()
                for scale in (0.5,1.0,2.0):
                    active=(name.startswith("shared") or lang=="es")
                    rr=resid*scale if active else None; x=gen(model,state,text,rr,seed,OUT/f"{cid}_s{seed}_{name}_x{scale}.wav")
                    n=min(len(x),len(base)); records.append({"language":lang,"case":cid,"ipa":text,"seed":seed,"pack":name,"kind":"learned","scale":scale,"active":active,"duration_s":len(x)/model.sample_rate,"baseline_duration_s":len(base)/model.sample_rate,"max_abs_diff":float((x[:n]-base[:n]).abs().max()),"mean_abs_diff":float((x[:n]-base[:n]).abs().mean()),"exact_equal":bool(torch.equal(x,base))})
                if active:
                    x=gen(model,state,text,rnd,seed,OUT/f"{cid}_s{seed}_{name}_random.wav");n=min(len(x),len(base));records.append({"language":lang,"case":cid,"ipa":text,"seed":seed,"pack":name,"kind":"random","scale":1.0,"active":True,"duration_s":len(x)/model.sample_rate,"baseline_duration_s":len(base)/model.sample_rate,"max_abs_diff":float((x[:n]-base[:n]).abs().max()),"mean_abs_diff":float((x[:n]-base[:n]).abs().mean()),"exact_equal":bool(torch.equal(x,base))})
    (OUT/"results.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n");print("records",len(records))

if __name__=="__main__":main()
