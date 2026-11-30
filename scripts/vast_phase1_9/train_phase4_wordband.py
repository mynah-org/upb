#!/usr/bin/env python3
"""Exploratory word-band local-LSD pilot for an Italian quantity marker.

Whisper timestamps delimit words, not phones.  The target band therefore uses
the complete aligned word containing IPA ``ː`` and is reported as exploratory;
it is not a validated gemination objective.
"""
from __future__ import annotations

import difflib
import json
import os
import random
import re
import sys
import time
from functools import partial
from pathlib import Path

import safetensors.torch
import soundfile as sf
import torch
from torch import nn

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts.data.audio_utils import convert_audio  # noqa: E402
from training.args import FlowArgs, OptimArgs, TrainArgs  # noqa: E402
from training.modules.builders import build_models  # noqa: E402

ROOT = Path("/root/upb-remote")
MODEL_DIR = ROOT / "hf_v3"
DATA = ROOT / "datasets/microcorpus"
ALIGN = ROOT / "artifacts/phase4_word_alignment/results.json"
OUT = ROOT / "artifacts/phase4_wordband"
SR = 24000
FRAME_RATE = 12.5


def norm(s: str) -> str:
    return re.sub(r"[^a-zàèéìòóùüñç]", "", s.lower())


def rows_by_filename() -> dict[str, dict]:
    out = {}
    for split in ("train", "dev", "test"):
        for line in (DATA / f"{split}.jsonl").read_text().splitlines():
            r = json.loads(line)
            out[r["filename"]] = r
    return out


def find_word_bands(rec: dict, row: dict) -> list[tuple[int, float, float]]:
    ref_words = row["transcript_original"].split()
    ref_norm = [norm(x) for x in ref_words]
    hyp = [norm(x.get("word", "")) for x in rec["matched_words"]]
    matcher = difflib.SequenceMatcher(a=ref_norm, b=hyp, autojunk=False)
    bands = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            continue
        for ri, hj in zip(range(i1, i2), range(j1, j2)):
            ipa_words = row["ipa"].split()
            if ri >= len(ipa_words) or "ː" not in ipa_words[ri]:
                continue
            w = rec["matched_words"][hj]
            bands.append((ri, float(w["start"]), float(w["end"])))
    return bands


def route_for_words(tokenizer, text: str, target_word_indexes: set[int]) -> torch.Tensor:
    words = text.split()
    char_spans = []
    cursor = 0
    for idx, word in enumerate(words):
        start = text.find(word, cursor)
        char_spans.append((start, start + len(word), idx))
        cursor = start + len(word)
    wanted = [(a, b) for a, b, idx in char_spans if idx in target_word_indexes]
    enc = tokenizer.tokenizer.encode(text)
    return torch.tensor([any(s < b and e > a for a, b in wanted) for s, e in enc.offsets], dtype=torch.bool)


def load_examples(model, mimi, tokenizer, align_records: list[dict], rows: dict[str, dict], device: torch.device) -> list[dict]:
    candidates = []
    all_it = [r for r in rows.values() if r["language"] == "it"]
    with torch.no_grad():
        for rec in align_records:
            row = rows[rec["filename"]]
            bands = find_word_bands(rec, row)
            if not bands:
                continue
            # Independent prompt: same-speaker different utterance if present.
            prompts = [p for p in all_it if p["speaker"] == row["speaker"] and p["filename"] != row["filename"]]
            prompt_row = prompts[0] if prompts else next(p for p in all_it if p["filename"] != row["filename"])
            arr, sr = sf.read(row["audio"], dtype="float32")
            prompt_arr, prompt_sr = sf.read(prompt_row["audio"], dtype="float32")
            if arr.ndim == 2: arr = arr.mean(axis=1)
            if prompt_arr.ndim == 2: prompt_arr = prompt_arr.mean(axis=1)
            target = convert_audio(torch.from_numpy(arr)[None, :], sr, SR, 1).clamp(-1, 1)
            prompt = convert_audio(torch.from_numpy(prompt_arr)[None, : min(len(prompt_arr), int(1.5 * prompt_sr))], prompt_sr, SR, 1).clamp(-1, 1)
            lat = mimi.encode_to_latent(target[None].to(device)).float()
            voice = mimi.encode_to_latent(prompt[None].to(device)).float()
            frame_mask = torch.zeros(lat.shape[1], dtype=torch.float32)
            for _, start, end in bands:
                lo = max(0, int(start * FRAME_RATE) - 1)
                hi = min(lat.shape[1], int(end * FRAME_RATE) + 2)
                frame_mask[lo:hi] = 1.0
            ipa_words = row["ipa"].split()
            target_indexes = {i for i, word in enumerate(ipa_words) if "ː" in word}
            route = route_for_words(tokenizer, row["ipa"], target_indexes)
            if not route.any() or not frame_mask.any():
                continue
            candidates.append({"row": row, "lat": lat.cpu(), "voice": voice.cpu(), "tokens": torch.tensor(tokenizer.encode(row["ipa"]), dtype=torch.long), "route": route, "frame_mask": frame_mask, "bands": bands, "prompt_filename": prompt_row["filename"]})
    return candidates


def train_arm(name: str, alpha: float, examples: list[dict], seed: int) -> dict:
    os.chdir(MODEL_DIR)
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path(f"/tmp/upb-{name}"), batch_size=1, grad_accum_steps=1, max_steps=100, compile=False, flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0, stats_ema_steps=0, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    model, mimi, _ = build_models(args)
    device = torch.device("cuda")
    model, mimi = model.to(device), mimi.to(device)
    model.train(); mimi.eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    residual = nn.Parameter(torch.zeros(model.flow_lm.conditioner.embed.embedding_dim, device=device))
    original_conditioner = model.flow_lm.conditioner.forward
    current_route = None

    def routed(tokens):
        y = original_conditioner(tokens)
        if current_route is None or tokens.shape[1] == 0:
            return y
        return y + current_route.to(y.device, y.dtype)[:, :, None] * residual[None, None, :]

    model.flow_lm.conditioner.forward = routed
    opt = torch.optim.AdamW([residual], lr=2e-4, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(seed)
    losses, local_losses, grads, exposures = [], [], [], []
    t0 = time.time()
    for step in range(100):
        ex = examples[rng.randrange(len(examples))]
        current_route = ex["route"][None]
        lat = ex["lat"].to(device); voice = ex["voice"].to(device); tokens = [ex["tokens"].to(device)]
        valid = torch.ones(lat.shape[:2], dtype=torch.bool, device=device)
        opt.zero_grad(set_to_none=True)
        normalized = (lat - model.flow_lm.emb_mean) / model.flow_lm.emb_std
        z = model.backbone_z(model.flow_lm, normalized, tokens, voice, torch.tensor([voice.shape[1]], device=device), cfg_dropout=True)
        sel_z, sel_target = z[valid], normalized[valid]
        noise = torch.randn_like(sel_target)
        values, _, _ = model.flow.loss(partial(model.flow_lm.flow_net, sel_z), noise, sel_target)
        frame_weights = 1.0 + (alpha - 1.0) * ex["frame_mask"].to(device)
        frame_weights_bt = frame_weights.unsqueeze(0)
        flow_loss = (values * frame_weights_bt[valid]).sum() / frame_weights_bt[valid].sum().clamp(min=1)
        is_eos = ~valid; is_eos[:, 0] = False
        shifted = torch.cat([valid[:, :1], valid[:, :-1]], dim=1)
        eos_logits = model.flow_lm.out_eos(z).squeeze(-1)
        eos_loss = ((is_eos * torch.nn.functional.softplus(-eos_logits) + ~is_eos * torch.nn.functional.softplus(eos_logits)) * shifted).sum() / shifted.sum().clamp(min=1)
        loss = flow_loss + model.args.eos_loss_weight * eos_loss
        loss.backward(); grad = float(residual.grad.norm()); opt.step()
        losses.append(float(loss.detach())); local_losses.append(float(flow_loss.detach())); grads.append(grad)
        exposures.append({"step": step + 1, "active_tokens": int(ex["route"].sum()), "local_frames": int(ex["frame_mask"].sum()), "bands": ex["bands"], "prompt_filename": ex["prompt_filename"]})
    pack = OUT / name; pack.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file({"residual": residual.detach().cpu()}, str(pack / "residual.safetensors"))
    result = {"name": name, "alpha": alpha, "steps": 100, "rows": len(examples), "trainable_parameters": int(residual.numel()), "elapsed_s": time.time() - t0, "peak_cuda_gib": torch.cuda.max_memory_allocated() / 1024**3, "residual_norm": float(residual.detach().norm()), "loss_first10": sum(losses[:10]) / 10, "loss_last10": sum(losses[-10:]) / 10, "local_loss_first10": sum(local_losses[:10]) / 10, "local_loss_last10": sum(local_losses[-10:]) / 10, "grad_mean": sum(grads) / len(grads), "exposure": exposures, "limitation": "word-band from Whisper word timestamps, not phone alignment; exploratory only"}
    (pack / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    del model, mimi
    torch.cuda.empty_cache()
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = rows_by_filename()
    align_records = [r for r in json.loads(ALIGN.read_text())["records"] if r["language"] == "it"]
    os.chdir(MODEL_DIR)
    # Build a temporary model only to encode/calculate routes once.
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path("/tmp/upb-p4-cache"), batch_size=1, grad_accum_steps=1, max_steps=1, compile=False, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    model, mimi, _ = build_models(args); device = torch.device("cuda"); model, mimi = model.to(device), mimi.to(device); model.eval(); mimi.eval()
    tokenizer = model.flow_lm.conditioner.tokenizer
    examples = load_examples(model, mimi, tokenizer, align_records, rows, device)
    del model, mimi; torch.cuda.empty_cache()
    if not examples: raise RuntimeError("no timestamped Italian quantity word bands")
    results = [train_arm("global_alpha1", 1.0, examples, 11), train_arm("local_wordband_alpha4", 4.0, examples, 11)]
    (OUT / "summary.json").write_text(json.dumps({"status": "COMPLETE", "examples": len(examples), "results": results}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
