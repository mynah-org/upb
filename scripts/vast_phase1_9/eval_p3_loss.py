#!/usr/bin/env python3
"""Held-out official flow/EOS loss comparison for residual packs.

This is a retention/objective diagnostic, not a phonetic correctness metric.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import soundfile as sf
import torch
import safetensors.torch

sys.path.insert(0, "/root/upb-pocket-tts")
sys.path.insert(0, "/root/upb-remote/.work/upb-remote")
from pocket_tts.data.audio_utils import convert_audio  # noqa: E402
from training.args import TrainArgs, FlowArgs, OptimArgs  # noqa: E402
from training.modules.builders import build_models  # noqa: E402
from train_residual_p3 import active_mask  # noqa: E402

ROOT = Path("/root/upb-remote")
MODEL_DIR = ROOT / "hf_v3"
DATA = ROOT / "datasets/microcorpus"
OUT = ROOT / "artifacts/p3_eval_loss.json"


def rows() -> list[dict]:
    out=[]
    for split in ["dev","test"]:
        out.extend(json.loads(x) for x in (DATA/f"{split}.jsonl").read_text().splitlines())
    return out


def main() -> None:
    os.chdir(MODEL_DIR); device=torch.device("cuda")
    args=TrainArgs(model_config="model.yaml",start_from_pretrained=True,batch_size=1,compile=False,flow_batch_multiplier=1,text_dropout=0.0,voice_dropout=0.0,flow=FlowArgs(type="lsd"),optim=OptimArgs(type="adamw"),sample_sentences=[])
    model,mimi,_=build_models(args); model,mimi=model.to(device).eval(),mimi.to(device).eval(); tok=model.flow_lm.conditioner.tokenizer
    pack_tensors={"baseline":torch.zeros(1024,device=device),"es_specific":safetensors.torch.load_file(str(ROOT/"artifacts/p3_residual/es_specific_100/residual.safetensors"))["residual"].to(device),"shared_es_it":safetensors.torch.load_file(str(ROOT/"artifacts/p3_residual/shared_es_it_100/residual.safetensors"))["residual"].to(device)}
    original=model.flow_lm.conditioner.forward; current=(None,None)
    def routed(tokens):
        y=original(tokens); mask,resid=current
        if mask is None or resid is None: return y
        return y + mask.to(y.device,y.dtype)[:,:,None]*resid[None,None,:]
    model.flow_lm.conditioner.forward=routed
    out=[]
    with torch.no_grad():
        for i,row in enumerate(rows()):
            arr,sr=sf.read(row["audio"],dtype="float32"); audio=torch.from_numpy(arr if arr.ndim==2 else arr[None,:]);
            if audio.ndim==2 and audio.shape[0]!=1: audio=audio.mean(0,keepdim=True)
            audio=convert_audio(audio,sr,24000,1).clamp(-1,1); target=audio[:,:min(audio.shape[-1],10*24000)]; prompt=audio[:,:min(audio.shape[-1],int(1.5*24000))]
            lat=mimi.encode_to_latent(target[None].to(device)).float(); voice=mimi.encode_to_latent(prompt[None].to(device)).float(); tokens=torch.tensor(tok.encode(row["ipa"]),device=device); route=active_mask(tok,row["ipa"],"r")[None]
            vals={"language":row["language"],"kind":row["kind"],"split":row["split"],"path":row["audio"],"active_tokens":int(route.sum())}
            for name,resid in pack_tensors.items():
                active=name=="shared_es_it" or (name=="es_specific" and row["language"]=="es")
                current=(route if active else torch.zeros_like(route),resid if active else None)
                torch.manual_seed(1000+i); loss,metrics=model(lat,torch.ones(lat.shape[:2],dtype=torch.bool,device=device),[tokens],voice,num_voice_prompt_frames=torch.tensor([voice.shape[1]],device=device))
                vals[name]={"active":active,"loss":float(loss),"flow_loss":float(metrics["flow_loss"]),"eos_loss":float(metrics["eos_loss"])}
            out.append(vals)
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n"); print("items",len(out))


if __name__=="__main__": main()
