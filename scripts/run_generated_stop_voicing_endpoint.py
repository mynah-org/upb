#!/usr/bin/env python3
"""Generate a matched decoded /t/-/d/ endpoint battery.

The files are a baseline capability diagnostic.  The independent voicing
audit, not the requested IPA symbol, must establish local realization.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path

import soundfile as sf
import torch


SR = 24_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audio_summary(path: Path) -> dict[str, float | int]:
    wave, sample_rate = sf.read(path, dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    return {
        "sample_rate": int(sample_rate),
        "samples": int(wave.size),
        "duration_s": float(wave.size / sample_rate),
        "rms": float((wave * wave).mean() ** 0.5),
        "peak": float(abs(wave).max()) if wave.size else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--voice", action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contexts", nargs="+", default=["a", "i", "n", "m"])
    parser.add_argument("--targets", nargs="+", default=["t", "d"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47, 71])
    parser.add_argument("--max-tokens", type=int, default=40)
    parser.add_argument("--frames-after-eos", type=int, default=3)
    parser.add_argument("--expected-model-sha256")
    parser.add_argument("--manifest-out", type=Path)
    args = parser.parse_args()
    if set(args.targets) != {"t", "d"}:
        raise ValueError("the matched voicing battery requires exactly targets t and d")

    config = args.config.expanduser().absolute()
    model_path = config.parent / "model.safetensors"
    if not config.is_file() or not model_path.is_file():
        raise FileNotFoundError(config)
    model_hash = sha256(model_path)
    if args.expected_model_sha256 and model_hash != args.expected_model_sha256:
        raise RuntimeError(f"model hash mismatch: {model_hash} != {args.expected_model_sha256}")

    pocket_root = os.environ.get("UPB_POCKET")
    if pocket_root:
        sys.path.insert(0, pocket_root)
    from pocket_tts import TTSModel

    voices = [{"label": label, "path": Path(path).expanduser().absolute()} for label, path in args.voice]
    for voice in voices:
        if not voice["path"].is_file():
            raise FileNotFoundError(voice["path"])
    args.out.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    previous_cwd = Path.cwd()
    started = time.time()
    os.chdir(config.parent)
    try:
        model = TTSModel.load_model(config=str(config)).eval()
    finally:
        os.chdir(previous_cwd)

    records = []
    for voice in voices:
        state = model.get_state_for_audio_prompt(str(voice["path"]), truncate=True)
        for context in args.contexts:
            for target in args.targets:
                for seed in args.seeds:
                    torch.manual_seed(seed)
                    text = f"{context} {target} {context}"
                    wave = model.generate_audio(
                        state, text, max_tokens=args.max_tokens,
                        frames_after_eos=args.frames_after_eos, copy_state=True,
                    ).detach().float().cpu().reshape(-1).numpy()
                    name = f"{voice['label']}_{context}_{target}_s{seed}.wav"
                    path = wav_dir / name
                    sf.write(path, wave, SR)
                    records.append({
                        "voice": voice["label"],
                        "voice_sha256": sha256(voice["path"]),
                        "context": context,
                        "target": target,
                        "ipa": text,
                        "seed": seed,
                        "file": f"wav/{name}",
                        "sha256": sha256(path),
                        "audio": audio_summary(path),
                    })

    manifest = {
        "status": "COMPLETE",
        "experiment": "generated_stop_voicing_endpoint",
        "hypothesis": "A requested voiced stop changes local closure voicing relative to a matched voiceless stop while preserving context.",
        "interpretation_contract": "The endpoint battery is diagnostic; independent natural/codec calibration, local alignment and neighboring-content checks are required for phonetic claims.",
        "model": {"config_filename": config.name, "model_filename": model_path.name, "model_sha256": model_hash, "parameters": int(sum(p.numel() for p in model.parameters()))},
        "tokenizer_sha256": sha256(config.parent / "tokenizer.json") if (config.parent / "tokenizer.json").is_file() else None,
        "voices": [{"label": v["label"], "filename": v["path"].name, "sha256": sha256(v["path"])} for v in voices],
        "conditions": {"contexts": args.contexts, "targets": args.targets, "seeds": args.seeds, "max_tokens": args.max_tokens, "frames_after_eos": args.frames_after_eos},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__, "pocket_tts": importlib.metadata.version("pocket-tts") if importlib.util.find_spec("pocket_tts") else None},
        "records": records,
        "files": len(records),
        "elapsed_s": time.time() - started,
    }
    output = args.manifest_out or (args.out / "manifest.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": manifest["status"], "files": len(records), "model_sha256": model_hash, "out": str(output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
