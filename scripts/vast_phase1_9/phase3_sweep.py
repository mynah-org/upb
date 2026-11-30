#!/usr/bin/env python3
"""Phase-3 residual dynamics with independent prompts and checkpoint sweep."""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import safetensors.torch
import soundfile as sf
import torch
from torch import nn

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts.data.audio_utils import convert_audio  # noqa: E402
from training.args import TrainArgs, FlowArgs, OptimArgs  # noqa: E402
from training.modules.builders import build_models  # noqa: E402

ROOT = Path("/root/upb-remote")
DATA = ROOT / "datasets/microcorpus"
MODEL_DIR = ROOT / "hf_v3"
OUT = ROOT / "artifacts/phase3_sweep"
SR = 24000


def read_rows(split: str = "train") -> list[dict]:
    return [json.loads(x) for x in (DATA / f"{split}.jsonl").read_text().splitlines()]


def mask_for(tokenizer, text: str, target: str = "r") -> torch.Tensor:
    enc = tokenizer.tokenizer.encode(text)
    out = torch.zeros(len(enc.ids), dtype=torch.bool)
    spans = [(i, i + 1) for i, ch in enumerate(text) if ch == target]
    for j, (a, b) in enumerate(enc.offsets):
        out[j] = any(a < end and b > start for start, end in spans)
    return out


def prompt_map(rows: list[dict]) -> dict[str, dict]:
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    lang_split: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["language"], row["split"], row["speaker"])].append(row)
        lang_split[(row["language"], row["split"])].append(row)
    result = {}
    for row in rows:
        same = [x for x in groups[(row["language"], row["split"], row["speaker"])] if x["audio"] != row["audio"]]
        if same:
            prompt = same[0]
            relation = "same_speaker_different_utterance"
        else:
            other = [x for x in lang_split[(row["language"], row["split"])] if x["speaker"] != row["speaker"]]
            prompt = other[0]
            relation = "different_speaker_fallback"
        result[row["audio"]] = {"row": prompt, "relation": relation, "overlap": row["audio"] == prompt["audio"]}
    return result


def read_audio(path: str) -> tuple[torch.Tensor, int]:
    arr, sr = sf.read(path, dtype="float32")
    wav = torch.from_numpy(arr if arr.ndim == 2 else arr[None, :])
    if wav.ndim == 2 and wav.shape[0] != 1:
        wav = wav.mean(0, keepdim=True)
    return wav, sr


def cache_examples(model, mimi, rows: list[dict], all_rows: list[dict], tokenizer, device: torch.device) -> list[dict]:
    pmap = prompt_map(all_rows)
    cached = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for row in rows:
            target, sr = read_audio(row["audio"])
            prompt, psr = read_audio(pmap[row["audio"]]["row"]["audio"])
            target = convert_audio(target, sr, SR, 1).clamp(-1, 1)
            prompt = convert_audio(prompt, psr, SR, 1).clamp(-1, 1)
            target = target[:, : min(target.shape[-1], 10 * SR)]
            prompt = prompt[:, : min(prompt.shape[-1], int(1.5 * SR))]
            lat = mimi.encode_to_latent(target[None].to(device)).float().cpu()
            voice = mimi.encode_to_latent(prompt[None].to(device)).float().cpu()
            tokens = torch.tensor(tokenizer.encode(row["ipa"]), dtype=torch.long)
            route = mask_for(tokenizer, row["ipa"], "r")
            if bool(route.any()):
                cached.append({"row": row, "prompt_row": pmap[row["audio"]]["row"], "prompt_relation": pmap[row["audio"]]["relation"], "prompt_overlap": pmap[row["audio"]]["overlap"], "lat": lat, "voice": voice, "tokens": tokens, "route": route, "frames": int(lat.shape[1])})
    if torch.cuda.is_available(): torch.cuda.synchronize()
    return cached, time.perf_counter() - t0


def train_run(model, mimi, cached: list[dict], name: str, steps: int, lr: float, seed: int) -> dict:
    device = torch.device("cuda")
    model.train()
    residual = nn.Parameter(torch.zeros(model.flow_lm.conditioner.embed.embedding_dim, device=device))
    original = model.flow_lm.conditioner.forward
    current_route = None

    def routed(tokens):
        y = original(tokens)
        if current_route is None: return y
        return y + current_route.to(y.device, y.dtype)[:, :, None] * residual[None, None, :]

    model.flow_lm.conditioner.forward = routed
    opt = torch.optim.AdamW([residual], lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(seed)
    logs=[]; t0=time.perf_counter()
    for step in range(1, steps + 1):
        ex = cached[rng.randrange(len(cached))]
        current_route = ex["route"][None]
        opt.zero_grad(set_to_none=True)
        lat, voice = ex["lat"].to(device), ex["voice"].to(device)
        loss, metrics = model(lat, torch.ones(lat.shape[:2], dtype=torch.bool, device=device), [ex["tokens"]], voice, num_voice_prompt_frames=torch.tensor([voice.shape[1]], device=device))
        loss.backward()
        grad = float(residual.grad.norm().detach()) if residual.grad is not None else 0.0
        opt.step()
        if torch.cuda.is_available(): torch.cuda.synchronize()
        logs.append({"step": step, "loss": float(loss.detach()), "flow_loss": float(metrics["flow_loss"]), "eos_loss": float(metrics["eos_loss"]), "grad_norm": grad, "residual_norm": float(residual.detach().norm()), "active_tokens": int(ex["route"].sum()), "frames": ex["frames"], "language": ex["row"]["language"], "prompt_relation": ex["prompt_relation"], "prompt_overlap": ex["prompt_overlap"]})
        if step % 100 == 0: print(name, step, logs[-1], flush=True)
    model.flow_lm.conditioner.forward = original
    pack=OUT/name; pack.mkdir(parents=True,exist_ok=True)
    safetensors.torch.save_file({"residual":residual.detach().cpu()},str(pack/"residual.safetensors"))
    result={"name":name,"steps":steps,"lr":lr,"seed":seed,"trainable_parameters":int(residual.numel()),"cached_rows":len(cached),"prompt_overlap_count":sum(x["prompt_overlap"] for x in logs),"prompt_relation_counts":{k:sum(x["prompt_relation"]==k for x in logs) for k in sorted({x["prompt_relation"] for x in logs})},"elapsed_update_s":time.perf_counter()-t0,"optimizer_updates":steps,"effective_batch_size":1,"residual_norm_final":float(residual.detach().norm()),"logs":logs}
    (pack/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    return result


def main() -> None:
    OUT.mkdir(parents=True,exist_ok=True); os.chdir(MODEL_DIR); device=torch.device("cuda")
    all_rows=read_rows("train"); es=[r for r in all_rows if r["language"]=="es" and r["kind"]=="trill"]; both=[r for r in all_rows if r["language"] in ("es","it") and r["kind"]=="trill"]
    rng=random.Random(20261129); rng.shuffle(es); rng.shuffle(both); es=es[:60]; both=both[:60]
    args=TrainArgs(model_config="model.yaml",start_from_pretrained=True,batch_size=1,grad_accum_steps=1,compile=False,flow_batch_multiplier=1,text_dropout=0.0,voice_dropout=0.0,flow=FlowArgs(type="lsd"),optim=OptimArgs(type="adamw"),sample_sentences=[])
    model,mimi,_=build_models(args); model,mimi=model.to(device),mimi.to(device); model.eval(); mimi.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    tok=model.flow_lm.conditioner.tokenizer
    es_cache, es_cache_s=cache_examples(model,mimi,es,all_rows,tok,device); both_cache,both_cache_s=cache_examples(model,mimi,both,all_rows,tok,device)
    results=[]
    results.append({"cache_s":es_cache_s,"rows":len(es_cache),"prompt_overlap_cache":sum(x["prompt_overlap"] for x in es_cache),"run":train_run(model,mimi,es_cache,"es_independent_lr2e4_1000",1000,2e-4,11)})
    results.append({"cache_s":both_cache_s,"rows":len(both_cache),"prompt_overlap_cache":sum(x["prompt_overlap"] for x in both_cache),"run":train_run(model,mimi,both_cache,"shared_independent_lr2e4_1000",1000,2e-4,11)})
    # A bounded LR comparison with the same Spanish examples and 300 updates.
    results.append({"cache_s":0,"rows":len(es_cache),"prompt_overlap_cache":sum(x["prompt_overlap"] for x in es_cache),"run":train_run(model,mimi,es_cache,"es_independent_lr1e3_300",300,1e-3,11)})
    (OUT/"summary.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n"); print(json.dumps([{k:v for k,v in x["run"].items() if k!="logs"} for x in results],ensure_ascii=False,indent=2))


if __name__=="__main__": main()
