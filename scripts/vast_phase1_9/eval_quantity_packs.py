#!/usr/bin/env python3
"""Free-running quantity pack probe plus Allosaurus timestamp audit."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import scipy.io.wavfile
import safetensors.torch
import torch

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts import TTSModel  # noqa: E402
from allosaurus.app import read_recognizer  # noqa: E402

ROOT = Path("/root/upb-remote")
MODEL_DIR = ROOT / "hf_v3"
OUT = ROOT / "artifacts/phase5_quantity_eval"
VOICE = ROOT / "voices/alba-mackenna/casual.wav"
CASES = [("front", "a iː a"), ("front_short", "a ɪ a"), ("stop", "t iː t"), ("stop_short", "t ɪ t"), ("sibilant", "s iː s"), ("sibilant_short", "s ɪ s")]


def route(tokenizer, text: str) -> torch.Tensor:
    spans=[]; start=0
    while True:
        p=text.find("iː",start)
        if p<0: break
        spans.append((p,p+2)); start=p+2
    enc=tokenizer.tokenizer.encode(text)
    return torch.tensor([any(a<e and b>s for s,e in spans) for a,b in enc.offsets], dtype=torch.bool).cuda()


def generate(model, state, text, residual, seed, path):
    cond=model.flow_lm.conditioner; original=cond.forward; r=route(cond.tokenizer,text)
    def routed(tokens):
        y=original(tokens)
        if residual is None or tokens.shape[1]==0: return y
        # The generation path may append a control token that is not present in
        # tokenizer.offsets.  Keep routing aligned to the actual conditioner
        # output and leave any extra positions inactive.
        mask=torch.zeros(y.shape[1],dtype=torch.bool,device=y.device)
        n=min(int(r.numel()),int(mask.numel()))
        mask[:n]=r[:n].to(y.device)
        return y+mask[None,:,None].to(y.dtype)*residual[None,None,:]
    cond.forward=routed
    try:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        x=model.generate_audio(state,text,frames_after_eos=3,copy_state=True).detach().float().cpu().reshape(-1)
        scipy.io.wavfile.write(str(path),model.sample_rate,x.numpy()); return x
    finally: cond.forward=original


def main():
    OUT.mkdir(parents=True,exist_ok=True); os.chdir(MODEL_DIR)
    model=TTSModel.load_model(config="model.yaml").to("cuda").eval(); state=model.get_state_for_audio_prompt(str(VOICE))
    packs={"baseline":None,"global":safetensors.torch.load_file(str(ROOT/"artifacts/phase5_quantity_train/global_alpha1_300/residual.safetensors"))["residual"].cuda(),"local":safetensors.torch.load_file(str(ROOT/"artifacts/phase5_quantity_train/local_phone_alpha8_300/residual.safetensors"))["residual"].cuda()}
    records=[]
    for pname,res in packs.items():
        for cid,text in CASES:
            for seed in (11,29):
                x=generate(model,state,text,res,seed,OUT/f"{pname}_{cid}_s{seed}.wav")
                records.append({"pack":pname,"case":cid,"ipa":text,"seed":seed,"duration_s":len(x)/model.sample_rate,"samples":len(x)})
    recognizer=read_recognizer()
    for rec in records:
        path=OUT/f"{rec['pack']}_{rec['case']}_s{rec['seed']}.wav"
        try:
            raw=recognizer.recognize(str(path),lang="eng",timestamp=True)
            rec["allosaurus_timestamp"] = raw
            rec["allosaurus_status"]="OK"
        except Exception as exc:
            rec["allosaurus_status"]="FAIL"; rec["allosaurus_error"]=f"{type(exc).__name__}: {exc}"
    (OUT/"results.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(records,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
