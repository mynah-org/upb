#!/usr/bin/env python3
"""Matched guided/unguided UPB endpoint and relabelling battery.

The guided arm uses the historical ``PhonemeBatchTTS`` sampler.  The generic
``TTSModel`` arm is retained as an explicit unguided control.  This script
records paired audio and provenance; it does not claim that requested IPA was
realized.  Independent acoustic, free-recognition and listening audits consume
the manifest later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


MODEL_SHA = "08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e"
TOKENIZER_SHA = "d2acc81a40a124ed3030ddfc20baf96a9c817378d71e713e1f53398261f7d66f"

CASES = [
    {"id": "es_trill", "text": "aˈra", "kind": "carrier", "contrast": "es_trill_tap"},
    {"id": "es_tap", "text": "aˈɾa", "kind": "carrier", "contrast": "es_trill_tap"},
    {"id": "es_perro_legacy", "text": "ˈpero", "kind": "carrier", "contrast": "es_relabel"},
    {"id": "es_perro_geminate", "text": "pˈerːo", "kind": "carrier", "contrast": "es_relabel"},
    {"id": "es_pero_tap", "text": "ˈpeɾo", "kind": "carrier", "contrast": "es_relabel"},
    {"id": "cs_r_caron", "text": "ˈr̝a", "kind": "carrier", "contrast": "cs_r_caron"},
    {"id": "it_geminate", "text": "aˈrːa", "kind": "carrier", "contrast": "it_gemination"},
    {"id": "it_short", "text": "aˈra", "kind": "carrier", "contrast": "it_gemination"},
    {"id": "ood_t_a_t", "text": "t a t", "kind": "isolated_ood", "contrast": "ood"},
    {"id": "ood_a_long", "text": "a aː", "kind": "isolated_ood", "contrast": "ood"},
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def audio_summary(wave: np.ndarray, sample_rate: int) -> dict[str, float | int]:
    wave = np.asarray(wave, dtype=np.float64).reshape(-1)
    return {
        "sample_rate": int(sample_rate),
        "samples": int(wave.size),
        "duration_s": float(wave.size / sample_rate),
        "rms": float(np.sqrt(np.mean(wave * wave) + 1e-12)) if wave.size else 0.0,
        "peak": float(np.max(np.abs(wave))) if wave.size else 0.0,
    }


def load_guided(args):
    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes.batch import PhonemeBatchTTS

    return PhonemeBatchTTS.load(
        args.model_dir,
        device="cuda",
        tokenizer=str(args.model_dir / "tokenizer.json"),
        n_bins=args.n_bins,
        temp=0.3,
        cfg=args.guided_cfg,
        eos_threshold=args.guided_eos_threshold,
        eos_countdown=1,
        n_steps=1,
        max_frames=375,
        voice_sec=5.0,
    )


def load_unguided(args):
    sys.path.insert(0, str(args.pocket_root))
    from pocket_tts import TTSModel

    previous = Path.cwd()
    os.chdir(args.model_dir)
    try:
        return TTSModel.load_model(config="model.yaml", temp=0.3, eos_threshold=-1.0).to("cuda").eval()
    finally:
        os.chdir(previous)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--pocket-root", type=Path, required=True)
    parser.add_argument("--phoneme-root", type=Path, required=True)
    parser.add_argument("--n-bins", type=int, default=4006)
    parser.add_argument("--voice", type=Path, action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guided-cfg", type=float, default=2.0)
    parser.add_argument("--guided-eos-threshold", type=float, default=-1.0)
    parser.add_argument("--seed", type=int, action="append", default=None)
    args = parser.parse_args()
    args.seed = args.seed or [11, 29]

    result_path = args.out
    result_path.parent.mkdir(parents=True, exist_ok=True)
    wav_root = result_path.parent / "wav"
    wav_root.mkdir(parents=True, exist_ok=True)
    guided = load_guided(args)
    unguided = load_unguided(args)
    voices = [(label, Path(path).absolute()) for label, path in args.voice]
    for _, path in voices:
        if not path.is_file():
            raise FileNotFoundError(path)

    records: list[dict] = []
    started = time.time()
    for voice_label, voice_path in voices:
        guided_voice = guided.voice_latents(str(voice_path))
        unguided_state = unguided.get_state_for_audio_prompt(str(voice_path), truncate=True)
        for case in CASES:
            for seed in args.seed:
                for mode in ("guided", "unguided"):
                    torch.manual_seed(int(seed))
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(int(seed))
                        torch.cuda.reset_peak_memory_stats()
                    t0 = time.time()
                    if mode == "guided":
                        wave = guided.generate([(case["text"], guided_voice)], seed=int(seed))[0]
                        frames = int(round(len(wave) / guided.samples_per_frame))
                    else:
                        audio = unguided.generate_audio(
                            unguided_state,
                            case["text"],
                            max_tokens=40,
                            frames_after_eos=3,
                            copy_state=True,
                        )
                        wave = audio.detach().float().cpu().reshape(-1).numpy()
                        frames = int(round(len(wave) / unguided.sample_rate * 12.5))
                    name = f"{voice_label}_{case['id']}_{mode}_s{seed}.wav"
                    path = wav_root / name
                    sf.write(path, np.asarray(wave, dtype="float32"), 24_000)
                    summary = audio_summary(wave, 24_000)
                    records.append(
                        {
                            "voice": voice_label,
                            "voice_path": str(voice_path),
                            "voice_sha256": sha256(voice_path),
                            "mode": mode,
                            "input_kind": case["kind"],
                            "contrast": case["contrast"],
                            "case_id": case["id"],
                            "text": case["text"],
                            "seed": int(seed),
                            "file": f"wav/{name}",
                            "audio": summary,
                            "mimi_frames_estimate": int(frames),
                            "elapsed_s": float(time.time() - t0),
                            "peak_cuda_allocated": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
                        }
                    )

    manifest = {
        "status": "COMPLETE",
        "experiment": "guided_regime_relabel",
        "model_sha256": sha256(args.model_dir / "model.safetensors"),
        "tokenizer_sha256": sha256(args.model_dir / "tokenizer.json"),
        "expected_model_sha256": MODEL_SHA,
        "expected_tokenizer_sha256": TOKENIZER_SHA,
        "guided": {"decoder": "PhonemeBatchTTS", "cfg": args.guided_cfg, "temperature": 0.3, "eos_threshold": args.guided_eos_threshold, "eos_countdown": 1, "voice_sec": 5.0, "text_normalization": "none"},
        "unguided": {"decoder": "TTSModel.generate_audio", "cfg": 1.0, "temperature": 0.3, "eos_threshold": -1.0, "frames_after_eos": 3, "max_tokens": 40, "truncate": True},
        "voices": [{"label": label, "path": str(path), "sha256": sha256(path)} for label, path in voices],
        "seeds": args.seed,
        "records": records,
        "elapsed_s": float(time.time() - started),
        "interpretation": "Matched audio and provenance only. Requested IPA realization requires independent class-blind acoustic/free-recognition/listening audits.",
    }
    manifest["model_hash_match"] = manifest["model_sha256"] == MODEL_SHA
    manifest["tokenizer_hash_match"] = manifest["tokenizer_sha256"] == TOKENIZER_SHA
    # Keep the manifest writable across the historical torch/numpy wrappers;
    # all expected numeric fields are normalized above, while an unexpected
    # path-like provenance value should not discard already generated audio.
    result_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps({"status": manifest["status"], "records": len(records), "model_hash_match": manifest["model_hash_match"], "tokenizer_hash_match": manifest["tokenizer_hash_match"]}, indent=2))


if __name__ == "__main__":
    main()
