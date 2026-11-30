#!/usr/bin/env python3
"""Reproduce the original Pocket serving call on the immutable Mixed23 snapshot.

This deliberately calls ``TTSModel.generate_audio_stream`` exactly as the
historical pocket server did: no explicit temperature, EOS threshold,
max_tokens, or frames-after-EOS override.  The manifest records the effective
resolved values and source hashes so a harness reproduction cannot be mistaken
for behavioral parity.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source_sha(obj) -> str:
    return hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--voice", type=Path, required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--seed", type=int, action="append", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    seeds = args.seed or [11, 29]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wav_root = args.out.parent / "wav"
    wav_root.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.pocket_root))
    from pocket_tts import TTSModel
    from pocket_tts.models.tts_model import prepare_text_prompt

    previous = Path.cwd()
    os.chdir(args.model_dir)
    try:
        # This is the call made by hybrid/tts/pocket/server.py for a custom
        # model config, with no generation overrides.
        model = TTSModel.load_model(config="model.yaml").to("cuda").eval()
        voice_state = model.get_state_for_audio_prompt(str(args.voice))
        prepared, frames_guess = prepare_text_prompt(
            args.text,
            model.pad_with_spaces_for_short_inputs,
            model.remove_semicolons,
            model.append_terminal_punctuation,
            model.capitalize_first_letter,
            model.replace_characters,
        )
        token_ids = list(model.flow_lm.conditioner.tokenizer.encode(prepared))
        records = []
        for seed in seeds:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            t0 = time.time()
            chunks = []
            for chunk in model.generate_audio_stream(
                voice_state, args.text, stop=None
            ):
                chunks.append(chunk.detach().float().cpu().reshape(-1).numpy())
            wave = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
            name = f"historical_seed{seed}.wav"
            sf.write(wav_root / name, wave, model.sample_rate)
            records.append({
                "seed": seed,
                "file": f"wav/{name}",
                "samples": int(wave.size),
                "duration_s": float(wave.size / model.sample_rate),
                "chunks": len(chunks),
                "elapsed_s": time.time() - t0,
            })
        result = {
            "status": "COMPLETE",
            "experiment": "A23-historical-serving-positive-control",
            "serving_source": "hybrid/tts/pocket/server.py -> TTSModel.generate_audio_stream",
            "model_dir": str(args.model_dir),
            "model_sha256": sha256(args.model_dir / "model.safetensors"),
            "tokenizer_sha256": sha256(args.model_dir / "tokenizer.json"),
            "model_yaml_sha256": sha256(args.model_dir / "model.yaml"),
            "voice": {"path": str(args.voice), "sha256": sha256(args.voice), "prompt_truncate": False},
            "text": args.text,
            "prepared_text": prepared,
            "token_ids": token_ids,
            "token_count": len(token_ids),
            "runtime": {
                "effective_temperature": float(model.temp),
                "effective_eos_threshold": float(model.eos_threshold),
                "noise_clamp": model.noise_clamp,
                "frames_after_eos_argument": None,
                "model_recommended_frames_after_eos": model.model_recommended_frames_after_eos,
                "effective_frames_after_eos_guess": int(frames_guess + 2),
                "max_tokens_argument": None,
                "effective_max_tokens": 50,
                "cfg": 1.0,
                "latent_feedback": "generated latent fed back framewise by generate_audio_stream",
                "normalization": "flow_lm.emb_std/emb_mean in decoder source",
                "eos_countdown": "decoder default; no serving override",
                "append_terminal_punctuation": model.append_terminal_punctuation,
                "capitalize_first_letter": model.capitalize_first_letter,
                "replace_characters": model.replace_characters,
                "sample_rate": model.sample_rate,
                "mimi_frame_rate": model.mimi.frame_rate,
            },
            "source_hashes": {
                "tts_model_py": source_sha(TTSModel.generate_audio_stream),
                "load_model_py": source_sha(TTSModel.load_model),
                "get_state_for_audio_prompt": source_sha(TTSModel.get_state_for_audio_prompt),
            },
            "records": records,
            "interpretation": "Known-good original generic serving control; not a claim that the requested text's phones were acoustically realized.",
        }
    finally:
        os.chdir(previous)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "text", "token_count", "runtime", "records")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
