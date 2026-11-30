#!/usr/bin/env python3
"""Actual canonical-segment UPB interface training, beyond SentencePiece spans."""
from __future__ import annotations

import argparse
import hashlib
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

from phonetic_interface import FEATURES, canonical_segments, segment_base, segment_features, tokenizer_initialization


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def rows(path: Path, limit: int) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()[:limit]]


def remap(rows_: list[dict], root: Path) -> None:
    for row in rows_:
        p = Path(row["audio"])
        if str(p).startswith("/root/upb-remote/"):
            row["audio"] = str(root / p.relative_to("/root/upb-remote"))


def audio(path: Path, convert_audio, sr: int, seconds: float) -> torch.Tensor:
    x, rate = sf.read(str(path), dtype="float32")
    if x.ndim == 2: x = x.mean(1)
    return convert_audio(torch.from_numpy(x)[None], rate, sr, 1).clamp(-1, 1)[:, :int(seconds * sr)]


def encode_row(row, prompt_row, tokenizer, segment_vocab, base_vocab, device, mimi, convert_audio, root):
    segs = canonical_segments(row["ipa"])
    ids = []
    for seg in segs:
        ids.append(segment_vocab.get(seg, 1))
    base = [base_vocab.get(segment_base(seg), 1) for seg in segs]
    feats = torch.tensor([segment_features(seg, row["language"]) for seg in segs], dtype=torch.float32)
    target = audio(Path(row["audio"]), convert_audio, 24000, 8.0)
    with torch.no_grad():
        lat = mimi.encode_to_latent(target[None].to(device)).float().cpu()[0]
        voice = mimi.encode_to_latent(audio(Path(prompt_row["audio"]), convert_audio, 24000, 1.5)[None].to(device)).float().cpu()[0]
    return {"id": row["filename"], "language": row["language"], "lat": lat, "voice": voice,
            "segments": torch.tensor(ids), "base": torch.tensor(base), "features": feats,
            "segment_count": len(segs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True); ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-limit", type=int, default=48); ap.add_argument("--dev-limit", type=int, default=16)
    ap.add_argument("--steps", type=int, default=500)
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.pocket_root)); sys.path.insert(0, str(Path(__file__).parent))
    from pocket_tts.data.audio_utils import convert_audio
    from training.args import FlowArgs, OptimArgs, TrainArgs
    from training.modules.builders import build_models
    device = torch.device("cuda"); old = Path.cwd(); os.chdir(args.model_dir)
    try:
        tr, dv = rows(args.data_dir / "train.jsonl", args.train_limit), rows(args.data_dir / "dev.jsonl", args.dev_limit)
        remap(tr + dv, args.data_dir.parent.parent)
        ta = TrainArgs(model_config="model.yaml", start_from_pretrained=True, batch_size=1, compile=False,
                       flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0,
                       flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
        model, mimi, _ = build_models(ta); model, mimi = model.to(device), mimi.to(device); model.eval(); mimi.eval()
        for p in model.parameters(): p.requires_grad_(False)
        tokenizer = model.flow_lm.conditioner.tokenizer; old_embed = model.flow_lm.conditioner.embed.weight.detach()
        segment_vocab = {"<pad>": 0, "<unk>": 1}
        base_vocab = {"<pad>": 0, "<unk>": 1}
        # Build the vocabulary from train only; dev OOV is reported rather than reconstructed.
        for row in tr:
            for seg in canonical_segments(row["ipa"]):
                segment_vocab.setdefault(seg, max(segment_vocab.values()) + 1)
                base_vocab.setdefault(segment_base(seg), max(base_vocab.values()) + 1)
        prompt_pool = tr + dv
        if len(prompt_pool) > 1:
            prompt_by_name = {r["filename"]: prompt_pool[(i + 1) % len(prompt_pool)] for i, r in enumerate(prompt_pool)}
        else:
            prompt_by_name = {prompt_pool[0]["filename"]: prompt_pool[0]}
        train = [encode_row(r, prompt_by_name[r["filename"]], tokenizer, segment_vocab, base_vocab, device, mimi, convert_audio, args.data_dir.parent.parent) for r in tr]
        dev = [encode_row(r, prompt_by_name[r["filename"]], tokenizer, segment_vocab, base_vocab, device, mimi, convert_audio, args.data_dir.parent.parent) for r in dv]
        dim = old_embed.shape[1]
        init = torch.zeros(max(segment_vocab.values()) + 1, dim)
        init_modes = {}
        for seg, idx in segment_vocab.items():
            if idx < 2: continue
            init[idx], init_modes[seg] = tokenizer_initialization(tokenizer, old_embed, segment_base(seg))
        result = {"status": "COMPLETE", "representation": "canonical_simultaneous_segments", "feature_names": FEATURES,
                  "segment_vocab": segment_vocab, "base_vocab": base_vocab, "init_modes": init_modes, "train_rows": len(train), "dev_rows": len(dev),
                  "train_segment_lengths": [x["segment_count"] for x in train], "dev_segment_lengths": [x["segment_count"] for x in dev],
                  "source_model_sha256": sha256(args.model_dir / "model.safetensors"), "arms": {},
                  "eos_protocol": "complete rows append one mask=False dummy latent; positive EOS at first invalid position",
                  "prompt_protocol": "prompt audio is deterministically drawn from a different corpus row when at least two rows exist"}
        contract = {"representation": result["representation"], "feature_names": FEATURES,
                    "segment_vocab": segment_vocab, "base_vocab": base_vocab,
                    "normalization": "NFC plus ASCII g mapped to IPA ɡ; simultaneous modifiers bundled; <wb> is boundary-only"}
        contract_path = args.out / "interface_contract.json"
        contract_path.write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n")
        result["interface_contract"] = str(contract_path); result["interface_contract_sha256"] = sha256(contract_path)
        for arm in ("atomic", "factorized", "factorized_lower2"):
            torch.manual_seed(20261201); random.seed(20261201)
            atomic = arm == "atomic"
            table_vocab = segment_vocab if atomic else base_vocab
            table = nn.Embedding(max(table_vocab.values()) + 1, dim).to(device)
            if atomic:
                table.weight.data.copy_(init.to(device))
            else:
                base_init = torch.zeros(max(base_vocab.values()) + 1, dim)
                for key, idx in base_vocab.items():
                    value, mode = tokenizer_initialization(tokenizer, old_embed, key)
                    base_init[idx] = value
                    init_modes.setdefault(key, mode)
                table.weight.data.copy_(base_init.to(device))
            proj = None if atomic else nn.Linear(len(FEATURES), dim, bias=False).to(device)
            if proj is not None: nn.init.zeros_(proj.weight)
            for p in table.parameters(): p.requires_grad_(True)
            params = list(table.parameters()) + ([] if proj is None else list(proj.parameters()))
            if arm == "factorized_lower2":
                for name, p in model.flow_lm.transformer.named_parameters():
                    if any(name.startswith(f"layers.{i}.") for i in (22, 23)): p.requires_grad_(True); params.append(p)
            current = {"segments": None, "base": None, "features": None}
            original = model.flow_lm.conditioner.forward
            def routed(tokens, _original=original, _table=table, _proj=proj, _atomic=atomic):
                base = _table(current["segments"] if _atomic else current["base"])
                return base if _proj is None else base + _proj(current["features"])
            model.flow_lm.conditioner.forward = routed
            opt = torch.optim.AdamW(params, lr=2e-4, betas=(.9, .95), weight_decay=0.0)
            def evaluate(items):
                model.eval(); vals=[]
                with torch.no_grad():
                    for ex in items:
                        for k in current: current[k] = ex[k][None].to(device) if k in ex else None
                        lat=ex["lat"].to(device); full=torch.cat([lat[None],torch.zeros(1,1,lat.shape[-1],device=device)],1)
                        mask=torch.ones(1,full.shape[1],dtype=torch.bool,device=device); mask[:,-1]=False
                        loss,met=model(full,mask,[ex["segments"].to(device)],ex["voice"][None].to(device),num_voice_prompt_frames=torch.tensor([ex["voice"].shape[0]],device=device))
                        vals.append((float(loss),float(met["flow_loss"]),float(met["eos_loss"])))
                model.train(); return {"loss":sum(x[0] for x in vals)/len(vals),"flow_loss":sum(x[1] for x in vals)/len(vals),"eos_loss":sum(x[2] for x in vals)/len(vals)}
            before=evaluate(dev); logs=[]; started=time.time(); model.train()
            for step in range(1,args.steps+1):
                ex=train[(step*37)%len(train)]
                current["segments"]=ex["segments"][None].to(device); current["base"]=ex["base"][None].to(device); current["features"]=ex["features"][None].to(device)
                lat=ex["lat"].to(device); full=torch.cat([lat[None],torch.zeros(1,1,lat.shape[-1],device=device)],1); mask=torch.ones(1,full.shape[1],dtype=torch.bool,device=device); mask[:,-1]=False
                opt.zero_grad(set_to_none=True); loss,met=model(full,mask,[ex["segments"].to(device)],ex["voice"][None].to(device),num_voice_prompt_frames=torch.tensor([ex["voice"].shape[0]],device=device)); loss.backward(); gn=float(torch.nn.utils.clip_grad_norm_(params,1.0)); opt.step()
                if step in (1,50,100,250,args.steps): logs.append({"step":step,"loss":float(loss.detach()),"flow_loss":float(met["flow_loss"]),"eos_loss":float(met["eos_loss"]),"grad_norm":gn})
            after=evaluate(dev); ck=args.out/f"{arm}.safetensors"; payload={"segment_weight":table.weight.detach().cpu()};
            if proj is not None: payload["feature_weight"]=proj.weight.detach().cpu()
            safetensors.torch.save_file(payload,str(ck)); result["arms"][arm]={"steps":args.steps,"trainable_parameters":sum(p.numel() for p in params),"before_dev":before,"after_dev":after,"logs":logs,"checkpoint":str(ck),"sha256":sha256(ck),"elapsed_s":time.time()-started,"selective_layers": [n for n,p in model.flow_lm.transformer.named_parameters() if p.requires_grad and arm=="factorized_lower2"]}
            model.flow_lm.conditioner.forward=original; model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        result["interpretation"]="Actual canonical segment interface training; free-running and acoustic promotion remain separate."
    finally: os.chdir(old)
    (args.out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"train_rows":result["train_rows"],"dev_rows":result["dev_rows"],"arms":list(result["arms"])},indent=2))


if __name__ == "__main__": main()
