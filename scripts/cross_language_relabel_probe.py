#!/usr/bin/env python3
"""Guided accessibility probe for alternate rhotic phonetic spellings."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf


CASES = [
    ("trill_a", "aˈra", "trill"),
    ("tap_a", "aˈɾa", "tap"),
    ("trill_geminate_notation", "aˈrːa", "trill_requested_through_geminate_notation"),
    ("trill_e", "eˈre", "trill"),
    ("tap_e", "eˈɾe", "tap"),
    ("trill_o", "oˈro", "trill"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True); ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True); ap.add_argument("--voice", type=Path, action="append", nargs=2, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--seed", type=int, action="append", default=None)
    ap.add_argument("--experiment-id", default="A25-cross-language-relabel-probe")
    args = ap.parse_args(); args.out.parent.mkdir(parents=True, exist_ok=True); wav_root=args.out.parent/"wav"; wav_root.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0,str(args.phoneme_root)); sys.path.insert(0,str(args.pocket_root))
    from hybrid.tts.phonemes.batch import PhonemeBatchTTS
    tts=PhonemeBatchTTS.load(args.model_dir,device="cuda",tokenizer=str(args.model_dir/"tokenizer.json"),n_bins=4006,temp=0.3,cfg=1.0,eos_threshold=-4.0,eos_countdown=1,n_steps=1,max_frames=375,voice_sec=5.0)
    records=[]
    for label,path in args.voice:
        voice=tts.voice_latents(str(path))
        for case_id,text,requested in CASES:
            for seed in args.seed or [11,29]:
                started=time.time(); wave=tts.generate([(text,voice)],seed=seed)[0]; name=f"{label}_{case_id}_s{seed}.wav"; sf.write(wav_root/name,np.asarray(wave,dtype="float32"),24000)
                records.append({"voice":label,"voice_sha256":sha256(path),"case_id":case_id,"text":text,"requested_property":requested,"seed":seed,"file":f"wav/{name}","duration_s":len(wave)/24000,"elapsed_s":time.time()-started})
    result={"status":"COMPLETE","experiment":args.experiment_id,"model_sha256":sha256(args.model_dir/"model.safetensors"),"tokenizer_sha256":sha256(args.model_dir/"tokenizer.json"),"guided":{"cfg":1.0,"temperature":0.3,"eos_threshold":-4.0,"eos_countdown":1,"lsd_steps":1},"records":records,"interpretation":"Accessibility and relabelling audio artifact only; alternate spelling success would not prove an independent motor primitive and requires class-blind acoustic/free-recognition/listening validation."}
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str)+"\n"); print(json.dumps({"status":result["status"],"records":len(records)},indent=2))


if __name__=="__main__": main()
