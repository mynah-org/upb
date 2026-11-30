#!/usr/bin/env python3
"""Free-running evaluation of canonical-segment atomic/factorized adapters."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import safetensors.torch
import soundfile as sf
import torch

from phonetic_interface import FEATURES, canonical_segments, segment_base, segment_features, tokenizer_initialization


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True); ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True); ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--training-result", type=Path, required=True); ap.add_argument("--voice", type=Path, action="append", nargs=2, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--experiment-id", default="B31-canonical-segment-interface-free-running")
    ap.add_argument("--include-init-control", action="store_true")
    args = ap.parse_args(); args.out.parent.mkdir(parents=True, exist_ok=True); wav_root=args.out.parent/"wav"; wav_root.mkdir(parents=True, exist_ok=True)
    if not args.training_result.exists() and args.training_result.parent.name.endswith("-LATEST"):
        candidates = sorted(args.training_result.parent.parent.glob("*-canonical-segment-interface-training-*/results.json"))
        if candidates: args.training_result = candidates[-1]
    training = json.loads(args.training_result.read_text()); seg_vocab=training["segment_vocab"]; base_vocab=training["base_vocab"]
    rows=[json.loads(x) for x in (args.data_dir/"test.jsonl").read_text().splitlines()[:12]]
    sys.path.insert(0,str(args.phoneme_root)); sys.path.insert(0,str(args.pocket_root))
    from hybrid.tts.phonemes.batch import PhonemeBatchTTS
    adapters={"baseline":None}
    if args.include_init_control: adapters["canonical_init"]="__INIT__"
    adapters.update({"atomic":"atomic.safetensors","factorized":"factorized.safetensors"})
    records=[]
    for arm, ck_name in adapters.items():
        tts=PhonemeBatchTTS.load(args.model_dir,device="cuda",tokenizer=str(args.model_dir/"tokenizer.json"),n_bins=4006,temp=0.3,cfg=1.0,eos_threshold=-4.0,eos_countdown=1,n_steps=1,max_frames=375,voice_sec=5.0)
        current={"segments":None,"base":None,"features":None}; original=tts.flow.conditioner.forward; adapter=None
        if ck_name:
            if ck_name == "__INIT__":
                old_embed=tts.flow.conditioner.embed.weight.detach(); w=torch.zeros(max(seg_vocab.values())+1,old_embed.shape[1],device="cuda")
                for seg, idx in seg_vocab.items():
                    if idx >= 2: w[idx]=tokenizer_initialization(tts.flow.conditioner.tokenizer,old_embed,segment_base(seg))[0].to("cuda")
            else:
                state=safetensors.torch.load_file(str(args.training_result.parent/ck_name),device="cuda"); w=state["segment_weight"]
            if arm=="atomic": adapter=torch.nn.Embedding(w.shape[0],w.shape[1],padding_idx=0).cuda()
            else: adapter=torch.nn.Embedding(w.shape[0],w.shape[1],padding_idx=0).cuda()
            adapter.weight.data.copy_(w)
            proj=None
            if arm=="factorized":
                proj=torch.nn.Linear(len(FEATURES),w.shape[1],bias=False).cuda(); proj.weight.data.copy_(state["feature_weight"])
            def routed(tokens,_adapter=adapter,_proj=proj,_arm=arm):
                base=_adapter(current["segments"] if _arm in ("atomic","canonical_init") else current["base"])
                return base if _proj is None else base+_proj(current["features"])
            tts.flow.conditioner.forward=routed
        def custom_tokens(ipa: str):
            segs=canonical_segments(ipa); ids=[seg_vocab.get(x,1) for x in segs]; bases=[base_vocab.get(segment_base(x),1) for x in segs]
            current["segments"]=torch.tensor(ids,dtype=torch.long)[None].cuda(); current["base"]=torch.tensor(bases,dtype=torch.long)[None].cuda()
            current["features"]=torch.tensor([segment_features(x,current["language"]) for x in segs],dtype=torch.float32)[None].cuda()
            return torch.tensor(ids if arm in ("atomic","canonical_init") else bases,dtype=torch.long)
        if arm != "baseline": tts.tokens=custom_tokens
        for label,path in args.voice:
            voice=tts.voice_latents(str(path))
            for row in rows:
                current["language"]=row["language"]
                started=time.time(); wave=tts.generate([(row["ipa"],voice)],seed=11)[0]
                name=f"{arm}_{label}_{row['filename']}.wav"; sf.write(wav_root/name,np.asarray(wave,dtype="float32"),24000)
                records.append({"arm":arm,"voice":label,"voice_sha256":sha256(path),"row":row["filename"],"language":row["language"],"text":row["ipa"],"segments":canonical_segments(row["ipa"]),"file":f"wav/{name}","duration_s":len(wave)/24000,"elapsed_s":time.time()-started})
        del tts; torch.cuda.empty_cache()
    result={"status":"COMPLETE","experiment":args.experiment_id,"model_sha256":sha256(args.model_dir/"model.safetensors"),"training_result":str(args.training_result),"training_result_sha256":sha256(args.training_result),"decoder":{"cfg":1.0,"temperature":0.3,"eos_threshold":-4.0,"eos_countdown":1,"lsd_steps":1},"rows":len(rows),"records":records,"interpretation":"Free-running canonical-segment adapter artifact with an unchanged historical baseline; independent acoustic realization, preservation and listening audits remain required."}
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str)+"\n"); print(json.dumps({"status":result["status"],"records":len(records),"rows":len(rows)},indent=2))


if __name__=="__main__": main()
