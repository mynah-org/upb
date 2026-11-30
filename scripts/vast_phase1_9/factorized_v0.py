#!/usr/bin/env python3
"""Factorized phonetic conditioning V0: explicit manner/modifier channels.

This is a prototype only. It preserves the existing LUT and adds a zero-init
feature projection into the same conditioning space; no claim of generalization
is made without a calibrated phonetic evaluator.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import safetensors.torch
import soundfile as sf
import torch
from torch import nn

sys.path.insert(0, "/root/upb-pocket-tts")
sys.path.insert(0, "/root/upb-remote/.work/upb-remote")
from pocket_tts.data.audio_utils import convert_audio  # noqa: E402
from training.args import TrainArgs, FlowArgs, OptimArgs  # noqa: E402
from training.modules.builders import build_models  # noqa: E402
from phase3_sweep import prompt_map, read_audio, read_rows  # noqa: E402

ROOT=Path("/root/upb-remote"); DATA=ROOT/"datasets/microcorpus"; MODEL_DIR=ROOT/"hf_v3"; OUT=ROOT/"artifacts/factorized_v0"; SR=24000
FEATURES=["trill_r","tap_r","manner_trill","manner_tap","labialized","long","stress_primary","stress_secondary","consonant_target","language_es","language_it","context_vowel"]

def feature_tensor(tokenizer,text,row):
    enc=tokenizer.tokenizer.encode(text); f=torch.zeros(len(enc.ids),len(FEATURES)); idx={x:i for i,x in enumerate(FEATURES)}
    for j,(a,b) in enumerate(enc.offsets):
        chars=text[a:b]
        if "r" in chars and "ɾ" not in chars: f[j,idx["trill_r"]]=1;f[j,idx["manner_trill"]]=1;f[j,idx["consonant_target"]]=1
        if "ɾ" in chars: f[j,idx["tap_r"]]=1;f[j,idx["manner_tap"]]=1;f[j,idx["consonant_target"]]=1
        if "ʷ" in chars:f[j,idx["labialized"]]=1
        if "ː" in chars:f[j,idx["long"]]=1
        if "ˈ" in chars:f[j,idx["stress_primary"]]=1
        if "ˌ" in chars:f[j,idx["stress_secondary"]]=1
        if f[j,idx["consonant_target"]]:
            if row["language"]=="es":f[j,idx["language_es"]]=1
            if row["language"]=="it":f[j,idx["language_it"]]=1
    return f

def main():
    OUT.mkdir(parents=True,exist_ok=True);os.chdir(MODEL_DIR);device=torch.device("cuda")
    all_rows=read_rows("train"); candidates=[r for r in all_rows if r["kind"] in ("trill","tap")];rng=random.Random(20261129);rng.shuffle(candidates);candidates=candidates[:80];pmap=prompt_map(all_rows)
    args=TrainArgs(model_config="model.yaml",start_from_pretrained=True,batch_size=1,compile=False,flow_batch_multiplier=1,text_dropout=0.0,voice_dropout=0.0,flow=FlowArgs(type="lsd"),optim=OptimArgs(type="adamw"),sample_sentences=[])
    model,mimi,_=build_models(args);model,mimi=model.to(device),mimi.to(device);model.eval();mimi.eval()
    for p in model.parameters():p.requires_grad_(False)
    tok=model.flow_lm.conditioner.tokenizer; cached=[];t_cache=time.perf_counter()
    with torch.no_grad():
        for row in candidates:
            target,sr=read_audio(row["audio"]);prompt,psr=read_audio(pmap[row["audio"]]["row"]["audio"]);target=convert_audio(target,sr,SR,1).clamp(-1,1)[:,:10*SR];prompt=convert_audio(prompt,psr,SR,1).clamp(-1,1)[:,:int(1.5*SR)]
            lat=mimi.encode_to_latent(target[None].to(device)).float().cpu();voice=mimi.encode_to_latent(prompt[None].to(device)).float().cpu();tokens=torch.tensor(tok.encode(row["ipa"]));features=feature_tensor(tok,row["ipa"],row)
            if bool(features.abs().sum()):cached.append({"row":row,"lat":lat,"voice":voice,"tokens":tokens,"features":features})
    if torch.cuda.is_available():torch.cuda.synchronize()
    proj=nn.Linear(len(FEATURES),model.flow_lm.conditioner.embed.embedding_dim,bias=False).to(device);nn.init.zeros_(proj.weight);original=model.flow_lm.conditioner.forward;current=None
    def routed(tokens):
        y=original(tokens)
        if current is None:return y
        return y+proj(current.to(y.device,y.dtype))
    model.flow_lm.conditioner.forward=routed
    # The zero output must leave the conditioning tensor exactly unchanged.
    probe=cached[0]["tokens"][None].to(device); before=original(probe); after=routed(probe); parity=bool(torch.equal(before,after))
    opt=torch.optim.AdamW(proj.parameters(),lr=2e-4,betas=(.9,.95),weight_decay=0.0);logs=[];t0=time.perf_counter();rng=random.Random(11)
    for step in range(1,301):
        ex=cached[rng.randrange(len(cached))];current=ex["features"][None];opt.zero_grad(set_to_none=True);lat,voice=ex["lat"].to(device),ex["voice"].to(device);loss,metrics=model(lat,torch.ones(lat.shape[:2],dtype=torch.bool,device=device),[ex["tokens"]],voice,num_voice_prompt_frames=torch.tensor([voice.shape[1]],device=device));loss.backward();g=float(proj.weight.grad.norm());opt.step();
        logs.append({"step":step,"loss":float(loss.detach()),"flow_loss":float(metrics["flow_loss"]),"eos_loss":float(metrics["eos_loss"]),"grad_norm":g,"weight_norm":float(proj.weight.detach().norm()),"active_features":int(ex["features"].abs().sum()),"language":ex["row"]["language"],"kind":ex["row"]["kind"]})
        if step%100==0:print(step,logs[-1],flush=True)
    pack=OUT/"feature_projection_300";pack.mkdir(parents=True,exist_ok=True);safetensors.torch.save_file({"projection_weight":proj.weight.detach().cpu()},str(pack/"factorized.safetensors"));result={"features":FEATURES,"feature_dim":len(FEATURES),"trainable_parameters":sum(p.numel() for p in proj.parameters()),"cached_rows":len(cached),"zero_init_bitwise_parity":parity,"cache_s":time.perf_counter()-t_cache,"train_s":time.perf_counter()-t0,"peak_cuda_gib":torch.cuda.max_memory_allocated()/1024**3,"logs":logs,"limitations":["whole-utterance LSD/EOS objective","eSpeak-derived IPA is not independent phone ground truth","no compositional promotion without held-out acoustic evaluation"]};(pack/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n");print(json.dumps({k:v for k,v in result.items() if k!="logs"},ensure_ascii=False,indent=2))

if __name__=="__main__":main()
