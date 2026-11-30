#!/usr/bin/env python3
"""Generate a paired quantity battery from an immutable Pocket-TTS endpoint.

This is a decoded-audio diagnostic, not a phonetic promotion test.  Each pair
uses the same voice prompt, context, and torch seed; only ``a`` versus ``aː``
changes.  The manifest records hashes and sample counts so an independent
waveform or phoneme evaluator can be applied without trusting the generator.

The Pocket-TTS source and model are deliberately supplied by arguments or
``UPB_POCKET``.  No machine-specific checkout or absolute research path is
embedded in the experiment.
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

import numpy as np
import soundfile as sf
import torch


SR = 24_000
QUANTITIES = {"short": "a", "long": "aː"}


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
    wave = np.asarray(wave, dtype=np.float64)
    return {
        "sample_rate": int(sample_rate),
        "samples": int(wave.size),
        "duration_s": float(wave.size / sample_rate),
        "rms": float(np.sqrt(np.mean(wave * wave) + 1e-12)),
        "peak": float(np.max(np.abs(wave)) if wave.size else 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--voice", action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contexts", nargs="+", default=["t", "b", "m", "s"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47, 71])
    parser.add_argument("--max-tokens", type=int, default=40)
    parser.add_argument("--frames-after-eos", type=int, default=3)
    parser.add_argument("--expected-model-sha256")
    parser.add_argument("--manifest-out", type=Path)
    parser.add_argument("--isolated", action="store_true", help="Generate only the vowel token, without contextual phones.")
    args = parser.parse_args()

    # Keep the snapshot directory around the config symlink.  ``Path.resolve``
    # would move a Hugging Face snapshot config into its blob store, breaking
    # the model.yaml-relative weights/tokenizer paths.
    config = args.config.expanduser().absolute()
    if not config.is_file():
        raise FileNotFoundError(config)
    model_path = config.parent / "model.safetensors"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    model_hash = sha256(model_path)
    if args.expected_model_sha256 and model_hash != args.expected_model_sha256:
        raise RuntimeError(f"model hash mismatch: {model_hash} != {args.expected_model_sha256}")

    pocket_root = os.environ.get("UPB_POCKET")
    if pocket_root:
        sys.path.insert(0, pocket_root)
    from pocket_tts import TTSModel

    args.out.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    voices = [{"label": label, "path": Path(path).resolve()} for label, path in args.voice]
    for voice in voices:
        if not voice["path"].is_file():
            raise FileNotFoundError(voice["path"])

    started = time.time()
    # Pocket-TTS resolves model.yaml-relative assets from the process cwd.
    # Enter the snapshot directory for loading, then all output paths remain
    # absolute/explicit and independent of that implementation detail.
    previous_cwd = Path.cwd()
    os.chdir(config.parent)
    try:
        model = TTSModel.load_model(config=str(config)).eval()
    finally:
        os.chdir(previous_cwd)
    records: list[dict] = []
    for voice in voices:
        state = model.get_state_for_audio_prompt(str(voice["path"]), truncate=True)
        voice_hash = sha256(voice["path"])
        contexts = ["isolated"] if args.isolated else args.contexts
        for context in contexts:
            for quantity, middle in QUANTITIES.items():
                for seed in args.seeds:
                    torch.manual_seed(seed)
                    text = middle if args.isolated else f"{context} {middle} {context}"
                    wave = model.generate_audio(
                        state,
                        text,
                        max_tokens=args.max_tokens,
                        frames_after_eos=args.frames_after_eos,
                        copy_state=True,
                    ).detach().float().cpu().reshape(-1).numpy()
                    name = f"{voice['label']}_{context}_{quantity}_s{seed}.wav"
                    path = wav_dir / name
                    sf.write(path, wave, SR)
                    records.append(
                        {
                            "voice": voice["label"],
                            "voice_sha256": voice_hash,
                            "context": context,
                            "quantity": quantity,
                            "ipa": text,
                            "seed": seed,
                            "file": f"wav/{name}",
                            "sha256": sha256(path),
                            "audio": audio_summary(path),
                        }
                    )

    manifest = {
        "status": "COMPLETE",
        "experiment": "generated_quantity_endpoint_audit",
        "hypothesis": "A quantity token changes the requested local vowel while preserving the surrounding generated phones.",
        "interpretation_contract": "Generation and paired decoded files are preserved; phonetic realization requires an independent localizer and acoustic evaluator.",
        "model": {
            "config_filename": config.name,
            "model_filename": model_path.name,
            "model_sha256": model_hash,
            "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        },
        "tokenizer_sha256": sha256(config.parent / "tokenizer.json") if (config.parent / "tokenizer.json").is_file() else None,
        "voices": [{"label": v["label"], "filename": v["path"].name, "sha256": sha256(v["path"])} for v in voices],
        "conditions": {"contexts": contexts, "isolated": args.isolated, "seeds": args.seeds, "max_tokens": args.max_tokens, "frames_after_eos": args.frames_after_eos},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__, "pocket_tts": importlib.metadata.version("pocket-tts") if importlib.util.find_spec("pocket_tts") else None},
        "records": records,
        "files": len(records),
        "elapsed_s": time.time() - started,
    }
    manifest_path = args.manifest_out or (args.out / "manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": manifest["status"], "files": len(records), "model_sha256": model_hash, "out": str(args.out)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
