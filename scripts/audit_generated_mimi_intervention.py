#!/usr/bin/env python3
"""Apply matched Mimi one-frame interventions to generated endpoint audio.

This is a generated-domain codec positive control.  It tests whether a known
80-ms local latent edit survives decoding with localized waveform effects. It
does not test whether the TTS model learned a phonetic capability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


SR = 24_000
FRAME_RATE = 12.5
FRAME_SAMPLES = int(round(SR / FRAME_RATE))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decode(mimi, latent: torch.Tensor, init_states) -> np.ndarray:
    steps = int(mimi.encoder_frame_rate / mimi.frame_rate)
    state = init_states(mimi, batch_size=1, sequence_length=latent.shape[1] * steps + 256)
    return mimi.decode_from_latent(latent, state).detach().float().cpu().numpy().reshape(-1)


def aligned_mae(base: np.ndarray, edited: np.ndarray, insert_frame: int) -> tuple[float | None, float | None]:
    boundary = min(len(base), (insert_frame + 1) * FRAME_SAMPLES)
    prefix = float(np.mean(np.abs(base[:boundary] - edited[:boundary]))) if boundary else None
    base_start = min(len(base), (insert_frame + 2) * FRAME_SAMPLES)
    edited_start = base_start + FRAME_SAMPLES
    count = min(len(base) - base_start, len(edited) - edited_start)
    suffix = float(np.mean(np.abs(base[base_start : base_start + count] - edited[edited_start : edited_start + count]))) if count > 0 else None
    return prefix, suffix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--wav-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-files", type=int, default=64)
    args = parser.parse_args()

    pocket_root = os.environ.get("UPB_POCKET")
    if pocket_root:
        import sys
        sys.path.insert(0, pocket_root)
    from pocket_tts import TTSModel
    from pocket_tts.modules.stateful_module import init_states

    config = args.config.expanduser().absolute()
    model_path = config.parent / "model.safetensors"
    previous_cwd = Path.cwd()
    os.chdir(config.parent)
    try:
        tts = TTSModel.load_model(config=str(config)).eval()
    finally:
        os.chdir(previous_cwd)
    mimi = tts.mimi.eval()
    manifest = json.loads(args.manifest.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    wav_out = args.out / "wav"
    wav_out.mkdir(parents=True, exist_ok=True)
    records = []
    failures = []

    for item in manifest["records"][: args.max_files]:
        source = args.wav_root / item["file"]
        try:
            wave, sample_rate = sf.read(source, dtype="float32")
            if wave.ndim == 2:
                wave = wave.mean(axis=1)
            if sample_rate != SR:
                raise ValueError(f"expected {SR} Hz source, got {sample_rate}")
            with torch.no_grad():
                latent = mimi.encode_to_latent(torch.from_numpy(wave)[None, None]).float()
                base = decode(mimi, latent, init_states)
                frame_count = int(latent.shape[1])
                target_frame = max(1, min(frame_count - 2, int(round(frame_count * 0.35))))
                control_frame = max(1, min(frame_count - 2, int(round(frame_count * 0.65))))
                target_latent = torch.cat([latent[:, : target_frame + 1], latent[:, target_frame : target_frame + 1], latent[:, target_frame + 1 :]], dim=1)
                control_latent = torch.cat([latent[:, : control_frame + 1], latent[:, control_frame : control_frame + 1], latent[:, control_frame + 1 :]], dim=1)
                target_wave = decode(mimi, target_latent, init_states)
                control_wave = decode(mimi, control_latent, init_states)
            stem = Path(item["file"]).stem
            target_path = wav_out / f"{stem}_target_duplicate.wav"
            control_path = wav_out / f"{stem}_control_duplicate.wav"
            sf.write(target_path, target_wave, SR)
            sf.write(control_path, control_wave, SR)
            target_prefix, target_suffix = aligned_mae(base, target_wave, target_frame)
            control_prefix, control_suffix = aligned_mae(base, control_wave, control_frame)
            records.append({
                "source": item["file"], "source_sha256": item["sha256"], "voice": item["voice"], "context": item["context"], "quantity": item["quantity"], "seed": item["seed"],
                "base_latent_frames": frame_count, "target_frame": target_frame, "control_frame": control_frame,
                "expected_added_s": 1 / FRAME_RATE, "base_duration_s": len(base) / SR, "target_duration_s": len(target_wave) / SR, "control_duration_s": len(control_wave) / SR,
                "target_prefix_mae": target_prefix, "target_suffix_aligned_mae": target_suffix, "control_prefix_mae": control_prefix, "control_suffix_aligned_mae": control_suffix,
                "target_file": f"wav/{target_path.name}", "control_file": f"wav/{control_path.name}", "target_sha256": sha256(target_path), "control_sha256": sha256(control_path),
            })
        except Exception as exc:
            failures.append({"file": item.get("file"), "error": f"{type(exc).__name__}: {exc}"})

    result = {
        "status": "CODEC_POSITIVE_CONTROL",
        "experiment": "generated_mimi_intervention",
        "model": {"config_filename": config.name, "model_sha256": sha256(model_path)},
        "source_manifest": str(args.manifest.name), "frame_rate_hz": FRAME_RATE, "records": records, "failures": failures,
        "interpretation": "A known one-frame latent duplication is a generated-domain codec control. Local prefix/suffix effects validate acoustic measurability only; they do not establish phonetic learning, target localization, or free-running preservation.",
    }
    (args.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "records": len(records), "failures": len(failures), "frame_rate_hz": FRAME_RATE}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
