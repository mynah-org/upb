#!/usr/bin/env python3
"""Inference-only segmentation probe using the historical guided sampler.

All arms reuse the pretrained tokenizer rows and Pocket decoder.  The probe
changes only the ID sequence supplied to the conditioner, so it measures the
cost and accessibility of segmentation choices without claiming adaptation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import types
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


CASES = [
    {"id": "es_trill", "text": "aˈra"},
    {"id": "es_tap", "text": "aˈɾa"},
    {"id": "es_relabel", "text": "pˈerːo"},
    {"id": "cs_r_caron", "text": "ˈr̝a"},
    {"id": "ood_spaced", "text": "t a t"},
]
MODIFIERS = set("ːˑ˞ʰʷʲˠˤ")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compact_segments(text: str) -> list[str]:
    segments: list[str] = []
    for char in text:
        if segments and (unicodedata.combining(char) or char in MODIFIERS):
            segments[-1] += char
        else:
            segments.append(char)
    return segments


def ids_for(text: str, tokenizer, mode: str) -> tuple[list[int], list[str], int]:
    backend = tokenizer.tokenizer
    if mode == "unigram":
        enc = backend.encode(text)
        return list(enc.ids), list(enc.tokens), sum(t.startswith("<0x") for t in enc.tokens)
    segments = compact_segments(text) if mode == "compact" else list(text)
    ids: list[int] = []
    tokens: list[str] = []
    fallback = 0
    for index, segment in enumerate(segments):
        enc = backend.encode(segment)
        piece_ids = list(enc.ids)
        piece_tokens = list(enc.tokens)
        # The normalizer adds the SentencePiece word-prefix token to each
        # isolated segment. Keep it only once; it is not a temporal phone.
        if index and piece_tokens and piece_tokens[0] == "▁":
            piece_ids, piece_tokens = piece_ids[1:], piece_tokens[1:]
        ids.extend(piece_ids)
        tokens.extend(piece_tokens)
        fallback += sum(t.startswith("<0x") for t in piece_tokens)
    return ids, tokens, fallback


def summary(wave: np.ndarray, sr: int, frames: int | None) -> dict:
    wave = np.asarray(wave, dtype=np.float64).reshape(-1)
    return {
        "sample_rate": sr,
        "samples": int(wave.size),
        "duration_s": float(wave.size / sr),
        "rms": float(np.sqrt(np.mean(wave * wave) + 1e-12)) if wave.size else 0.0,
        "mimi_frames": int(frames) if frames is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--pocket-root", type=Path, required=True)
    parser.add_argument("--phoneme-root", type=Path, required=True)
    parser.add_argument("--n-bins", type=int, default=4006)
    parser.add_argument("--voice", type=Path, action="append", nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", default=None)
    args = parser.parse_args()
    seeds = args.seed or [11, 29]

    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes.batch import PhonemeBatchTTS

    tts = PhonemeBatchTTS.load(
        args.model_dir, device="cuda", tokenizer=str(args.model_dir / "tokenizer.json"),
        n_bins=args.n_bins, temp=0.3, cfg=1.0, eos_threshold=-1.0,
        eos_countdown=1, n_steps=1, max_frames=375, voice_sec=5.0,
    )
    original_tokens = tts.tokens
    records = []
    wav_root = args.out.parent / "wav"
    wav_root.mkdir(parents=True, exist_ok=True)
    for voice_label, raw_voice in args.voice:
        voice_path = Path(raw_voice).absolute()
        voice = tts.voice_latents(str(voice_path))
        for case in CASES:
            for mode in ("unigram", "compact", "codepoint"):
                ids, token_strings, fallback = ids_for(case["text"], tts.flow.conditioner.tokenizer, mode)

                def custom_tokens(self, _ipa, _ids=tuple(ids)):
                    return torch.tensor(_ids, dtype=torch.long)

                tts.tokens = types.MethodType(custom_tokens, tts)
                for seed in seeds:
                    started = time.time()
                    latent_rows = [[]]
                    wave = tts.generate([(case["text"], voice)], seed=int(seed))[0]
                    frames = int(round(len(wave) / tts.samples_per_frame))
                    name = f"{voice_label}_{case['id']}_{mode}_s{seed}.wav"
                    path = wav_root / name
                    sf.write(path, np.asarray(wave, dtype="float32"), 24_000)
                    records.append({
                        "voice": voice_label, "voice_path": str(voice_path),
                        "case_id": case["id"], "text": case["text"], "mode": mode,
                        "seed": int(seed), "token_ids": ids, "token_strings": token_strings,
                        "token_length": len(ids), "byte_fallback_count": fallback,
                        "file": f"wav/{name}", "audio": summary(wave, 24_000, frames),
                        "elapsed_s": float(time.time() - started),
                    })
    tts.tokens = original_tokens
    result = {
        "status": "COMPLETE",
        "experiment": "segmentation_inference_probe",
        "model_sha256": sha256(args.model_dir / "model.safetensors"),
        "tokenizer_sha256": sha256(args.model_dir / "tokenizer.json"),
        "guided": {"cfg": 1.0, "temperature": 0.3, "eos_threshold": -1.0, "eos_countdown": 1, "voice_sec": 5.0},
        "modes": ["unigram", "compact", "codepoint"], "seeds": seeds,
        "records": records,
        "interpretation": "Inference-only ID-sequence comparison. Compact simultaneous modifiers are bundled; codepoint mode is an explicit sequential-modifier stress control. No training or phonetic promotion follows from duration or waveform change.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps({"status": result["status"], "records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
