#!/usr/bin/env python3
"""Small, valid UPB interface-migration training arms.

Both arms retain the Mixed23 backbone, tokenizer rows, Mimi and voice prompt.
Only a zero-initialized interface residual is trained:

* atomic: a learned residual keyed by the canonical token span;
* factorized: a learned linear residual from explicit phonetic features.

The arms use identical utterances, token positions, optimizer steps and
speaker-disjoint dev rows.  Complete utterances append one masked dummy frame,
so the first invalid position receives positive EOS supervision.  This is a
teacher-forced interface-learning prototype; free-running promotion is a
separate required evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import unicodedata
from pathlib import Path

import safetensors.torch
import soundfile as sf
import torch
from torch import nn


FEATURES = [
    "place_labial", "place_coronal", "place_dorsal", "place_pharyngeal",
    "manner_stop", "manner_fricative", "manner_nasal", "manner_liquid",
    "manner_tap", "manner_trill", "voice", "aspiration", "nasalization",
    "labialization", "palatalization", "pharyngealization", "vowel_high",
    "vowel_low", "vowel_back", "vowel_round", "length", "stress_primary",
    "stress_secondary", "tone", "language_es", "language_it",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_rows(path: Path, limit: int) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return rows[:limit]


def remap_manifest_audio(rows: list[dict], remote_root: Path) -> None:
    """Resolve manifests produced in the historical /root/upb-remote tree."""
    for row in rows:
        path = Path(row["audio"])
        marker = Path("/root/upb-remote")
        if str(path).startswith(str(marker) + "/"):
            row["audio"] = str(remote_root / path.relative_to(marker))
            continue
        try:
            if path.exists():
                continue
        except PermissionError:
            pass
        try:
            row["audio"] = str(remote_root / path.relative_to(marker))
        except ValueError:
            pass


def read_audio(path: Path, sr: int, convert_audio):
    x, source_sr = sf.read(str(path), dtype="float32")
    if x.ndim == 2:
        x = x.mean(axis=1)
    wave = torch.from_numpy(x)[None]
    return convert_audio(wave, source_sr, sr, 1).clamp(-1, 1)


def span_features(span: str, language: str) -> list[float]:
    s = unicodedata.normalize("NFC", span)
    f = {key: 0.0 for key in FEATURES}
    if any(c in s for c in "pbmɸβ"): f["place_labial"] = 1
    if any(c in s for c in "tdsznrlɾɹʃʒ"): f["place_coronal"] = 1
    if any(c in s for c in "kgŋxɣ"): f["place_dorsal"] = 1
    if any(c in s for c in "ʕħʢʜ"): f["place_pharyngeal"] = 1
    if any(c in s for c in "pbtdkg"): f["manner_stop"] = 1
    if any(c in s for c in "fvs zʃʒxɣhθð"): f["manner_fricative"] = 1
    if any(c in s for c in "mnŋɲ"): f["manner_nasal"] = 1
    if any(c in s for c in "lrɹʎjɰ"): f["manner_liquid"] = 1
    if "ɾ" in s: f["manner_tap"] = 1
    if "r" in s and "ɾ" not in s: f["manner_trill"] = 1
    if any(c in s for c in "bdg v z ʒ ɣ".split()): f["voice"] = 1
    if "ʰ" in s: f["aspiration"] = 1
    if "̃" in s: f["nasalization"] = 1
    if "ʷ" in s: f["labialization"] = 1
    if "ʲ" in s: f["palatalization"] = 1
    if any(c in s for c in "ˤˁ"): f["pharyngealization"] = 1
    if any(c in s for c in "i e y ø ɪ ʏ".split()): f["vowel_high"] = 1
    if any(c in s for c in "a ɑ æ".split()): f["vowel_low"] = 1
    if any(c in s for c in "u o ɯ ɤ".split()): f["vowel_back"] = 1
    if any(c in s for c in "u o y ø ʊ ʏ".split()): f["vowel_round"] = 1
    if "ː" in s or "ˑ" in s: f["length"] = 1
    if "ˈ" in s: f["stress_primary"] = 1
    if "ˌ" in s: f["stress_secondary"] = 1
    if any(c in s for c in "˥˦˧˨˩"): f["tone"] = 1
    f["language_es"] = float(language == "es")
    f["language_it"] = float(language == "it")
    return [f[key] for key in FEATURES]


def token_interface(tokenizer, text: str, language: str, atom_ids: dict[str, int]):
    enc = tokenizer.tokenizer.encode(text)
    ids = torch.tensor(enc.ids, dtype=torch.long)
    feats, atoms = [], []
    for start, end in enc.offsets:
        span = text[start:end] if end > start else ""
        key = unicodedata.normalize("NFC", span) or "<empty>"
        atom_ids.setdefault(key, len(atom_ids) + 2)
        atoms.append(atom_ids[key])
        feats.append(span_features(span, language))
    if len(feats) != len(ids):
        raise RuntimeError("token/offset length mismatch")
    return ids, torch.tensor(atoms, dtype=torch.long), torch.tensor(feats, dtype=torch.float32)


def cache_examples(rows, prompt_pool, tokenizer, mimi, convert_audio, sr, device, atom_ids):
    out = []
    for row in rows:
        target = read_audio(Path(row["audio"]), sr, convert_audio)[:, : 8 * sr]
        prompt_row = next((candidate for candidate in prompt_pool if candidate["filename"] != row["filename"]), row)
        voice = read_audio(Path(prompt_row["audio"]), sr, convert_audio)[:, : int(1.5 * sr)]
        with torch.no_grad():
            lat = mimi.encode_to_latent(target[None].to(device)).float().cpu()[0]
            voice_lat = mimi.encode_to_latent(voice[None].to(device)).float().cpu()[0]
        ids, atoms, feats = token_interface(tokenizer, row["ipa"], row["language"], atom_ids)
        if feats.abs().sum() == 0:
            continue
        out.append({"id": row["filename"], "prompt_id": prompt_row["filename"], "language": row["language"], "lat": lat,
                    "voice": voice_lat, "tokens": ids, "atoms": atoms, "features": feats})
    return out


def evaluate(model, examples, adapter, current, device, arm):
    model.eval()
    vals = []
    with torch.no_grad():
        for ex in examples:
            current["atoms"] = ex["atoms"][None].to(device)
            current["features"] = ex["features"][None].to(device)
            lat = ex["lat"].to(device)
            pad = torch.zeros(1, 1, lat.shape[-1], device=device, dtype=lat.dtype)
            full = torch.cat([lat[None], pad], dim=1)
            mask = torch.ones(1, full.shape[1], dtype=torch.bool, device=device)
            mask[:, -1] = False
            loss, metrics = model(full, mask, [ex["tokens"].to(device)], ex["voice"][None].to(device),
                                  num_voice_prompt_frames=torch.tensor([ex["voice"].shape[0]], device=device))
            vals.append({"loss": float(loss), "flow_loss": float(metrics["flow_loss"]), "eos_loss": float(metrics["eos_loss"])})
    model.train()
    return {key: sum(v[key] for v in vals) / max(1, len(vals)) for key in vals[0]} if vals else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-limit", type=int, default=16)
    ap.add_argument("--dev-limit", type=int, default=8)
    ap.add_argument("--steps", type=int, default=160)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.pocket_root))
    from pocket_tts.data.audio_utils import convert_audio
    from training.args import FlowArgs, OptimArgs, TrainArgs
    from training.modules.builders import build_models

    device = torch.device("cuda")
    os_cwd = Path.cwd()
    import os
    os.chdir(args.model_dir)
    try:
        train_rows = load_rows(args.data_dir / "train.jsonl", args.train_limit)
        dev_rows = load_rows(args.data_dir / "dev.jsonl", args.dev_limit)
        remap_manifest_audio(train_rows + dev_rows, args.data_dir.parent.parent)
        prompt_pool = train_rows + dev_rows
        train_args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, batch_size=1,
                               compile=False, flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0,
                               flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
        model, mimi, _ = build_models(train_args)
        model, mimi = model.to(device), mimi.to(device)
        model.eval(); mimi.eval()
        for p in model.parameters(): p.requires_grad_(False)
        tokenizer = model.flow_lm.conditioner.tokenizer
        atom_ids: dict[str, int] = {}
        train = cache_examples(train_rows, prompt_pool, tokenizer, mimi, convert_audio, 24000, device, atom_ids)
        dev = cache_examples(dev_rows, prompt_pool, tokenizer, mimi, convert_audio, 24000, device, atom_ids)
        if not train or not dev:
            raise RuntimeError(f"insufficient cached examples train={len(train)} dev={len(dev)}")
        dim = model.flow_lm.conditioner.embed.embedding_dim
        results = {"status": "COMPLETE", "train_rows": len(train), "dev_rows": len(dev),
                   "feature_names": FEATURES, "feature_dim": len(FEATURES), "atomic_vocab": len(atom_ids) + 2,
                   "atomic_ids": atom_ids,
                   "arms": {}, "eos_protocol": "append one dummy latent with mask=False; positive EOS at first invalid position"}
        for arm in ("atomic", "factorized"):
            torch.manual_seed(20261130); random.seed(20261130)
            if arm == "atomic":
                adapter = nn.Embedding(len(atom_ids) + 2, dim, padding_idx=0).to(device)
            else:
                adapter = nn.Linear(len(FEATURES), dim, bias=False).to(device)
            nn.init.zeros_(adapter.weight)
            current = {"atoms": None, "features": None}
            original = model.flow_lm.conditioner.forward
            def routed(tokens, _original=original, _adapter=adapter, _arm=arm):
                y = _original(tokens)
                if current["atoms"] is None:
                    return y
                delta = _adapter(current["atoms"] if _arm == "atomic" else current["features"])
                return y + delta.to(y.dtype)
            model.flow_lm.conditioner.forward = routed
            probe = train[0]["tokens"][None].to(device)
            parity = bool(torch.equal(original(probe), routed(probe)))
            opt = torch.optim.AdamW(adapter.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=0.0)
            before = evaluate(model, dev, adapter, current, device, arm)
            logs = []
            started = time.time()
            model.train()
            for step in range(1, args.steps + 1):
                ex = train[(step * 37) % len(train)]
                current["atoms"] = ex["atoms"][None].to(device)
                current["features"] = ex["features"][None].to(device)
                lat = ex["lat"].to(device)
                full = torch.cat([lat[None], torch.zeros(1, 1, lat.shape[-1], device=device, dtype=lat.dtype)], dim=1)
                mask = torch.ones(1, full.shape[1], dtype=torch.bool, device=device); mask[:, -1] = False
                opt.zero_grad(set_to_none=True)
                loss, metrics = model(full, mask, [ex["tokens"].to(device)], ex["voice"][None].to(device),
                                      num_voice_prompt_frames=torch.tensor([ex["voice"].shape[0]], device=device))
                loss.backward()
                grad = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0))
                opt.step()
                if step in (1, 10, 40, 80, 120, args.steps):
                    logs.append({"step": step, "loss": float(loss), "flow_loss": float(metrics["flow_loss"]),
                                 "eos_loss": float(metrics["eos_loss"]), "grad_norm_preclip": grad,
                                 "adapter_norm": float(adapter.weight.detach().norm())})
            after = evaluate(model, dev, adapter, current, device, arm)
            ck = args.out / f"{arm}_interface.safetensors"
            safetensors.torch.save_file({"weight": adapter.weight.detach().cpu()}, str(ck))
            results["arms"][arm] = {"trainable_parameters": sum(p.numel() for p in adapter.parameters()),
                                    "zero_init_bitwise_parity": parity, "before_dev": before, "after_dev": after,
                                    "steps": args.steps, "elapsed_s": time.time() - started, "logs": logs,
                                    "checkpoint": str(ck), "sha256": sha256(ck)}
            model.flow_lm.conditioner.forward = original
            del adapter
            torch.cuda.empty_cache()
        results["interpretation"] = "Teacher-forced interface migration evidence only; free-running phonetic realization, held-out combinations, preservation and serving cost remain pending."
    finally:
        os.chdir(os_cwd)
    (args.out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": results["status"], "train_rows": results["train_rows"], "dev_rows": results["dev_rows"], "arms": list(results["arms"])}, indent=2))


if __name__ == "__main__":
    main()
