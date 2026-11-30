#!/usr/bin/env python3
"""E02: bounded Mimi latent temporal-extension oracle on Beja quantity clips.

This is a codec control-ceiling test, not a TTS phonetic-promotion metric.
It duplicates one target latent frame (and one matched non-target frame),
decodes both, and measures duration plus pre/post waveform preservation.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts import TTSModel
from pocket_tts.data.audio_utils import convert_audio
from pocket_tts.modules.stateful_module import init_states

ROOT = Path("/root/upb-remote")
MODEL = ROOT / "hf_v3"
DATA = ROOT / "datasets/doreco_beja_quantity/metadata.jsonl"
OUT = ROOT / "artifacts/phase7_codec_intervention"
SR = 24000


def read_audio(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(1)
    return convert_audio(torch.from_numpy(x)[None, :], sr, SR, 1).clamp(-1, 1)


def decode(mimi, latent):
    steps = int(mimi.encoder_frame_rate / mimi.frame_rate)
    state = init_states(mimi, batch_size=1, sequence_length=latent.shape[1] * steps + 256)
    return mimi.decode_from_latent(latent, state).detach().float().cpu().numpy().reshape(-1)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-12))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    selected = []
    for speaker in sorted({r["speaker"] for r in rows}):
        for typ in ("short", "long"):
            pool = [r for r in rows if r["speaker"] == speaker and any(t["type"] == typ for t in r["targets"])]
            selected.extend(pool[:3])
    os.chdir(MODEL)
    model = TTSModel.load_model(config="model.yaml").to("cuda").eval()
    model.mimi.eval()
    records = []
    with torch.no_grad():
        for idx, row in enumerate(selected):
            source = read_audio(row["audio"])
            latent = model.mimi.encode_to_latent(source[None].cuda()).float()
            base = decode(model.mimi, latent)
            target = next(t for t in row["targets"] if t["type"] in ("short", "long"))
            nframes = latent.shape[1]
            lo = max(0, min(nframes - 1, int(float(target["start_s"]) * 12.5)))
            hi = max(lo + 1, min(nframes, int(float(target["end_s"]) * 12.5) + 1))
            insert = max(lo, min(hi - 1, (lo + hi - 1) // 2))
            # Duplicate one frame inside the labelled phone.
            target_latent = torch.cat([latent[:, : insert + 1], latent[:, insert : insert + 1], latent[:, insert + 1 :]], dim=1)
            # Matched control: duplicate one frame outside all target bands.
            occupied = set()
            for t in row["targets"]:
                occupied.update(range(max(0, int(float(t["start_s"]) * 12.5)), min(nframes, int(float(t["end_s"]) * 12.5) + 1)))
            candidates = [j for j in range(1, nframes - 1) if j not in occupied]
            control_insert = candidates[len(candidates) // 2] if candidates else 0
            control_latent = torch.cat([latent[:, : control_insert + 1], latent[:, control_insert : control_insert + 1], latent[:, control_insert + 1 :]], dim=1)
            target_wave = decode(model.mimi, target_latent)
            control_wave = decode(model.mimi, control_latent)
            # Compare unchanged prefix; compare suffix after compensating for the
            # inserted 80 ms frame. These are codec-locality diagnostics only.
            shift = int(round(SR / 12.5))
            pre_end = min(len(base), max(0, (insert + 1) * shift))
            post_start = min(len(base), (insert + 2) * shift)
            post_n = min(len(base) - post_start, len(target_wave) - post_start - shift)
            pre_err = float(np.mean(np.abs(base[:pre_end] - target_wave[:pre_end]))) if pre_end else None
            post_err = float(np.mean(np.abs(base[post_start:post_start + post_n] - target_wave[post_start + shift:post_start + shift + post_n]))) if post_n > 0 else None
            records.append({
                "id": row["id"], "speaker": row["speaker"], "split": row["split"], "target_type": target["type"],
                "target_duration_s": target["duration_s"], "base_frames": int(nframes), "target_frame": int(insert),
                "control_frame": int(control_insert), "base_duration_s": len(base) / SR,
                "target_intervention_duration_s": len(target_wave) / SR, "control_duration_s": len(control_wave) / SR,
                "expected_added_s": 1 / 12.5, "prefix_mae": pre_err, "suffix_aligned_mae": post_err,
                "base_rms": rms(base), "target_rms": rms(target_wave), "control_rms": rms(control_wave),
            })
            if idx < 4:
                sf.write(OUT / f"{idx:02d}_base.wav", base, SR)
                sf.write(OUT / f"{idx:02d}_target_duplicate.wav", target_wave, SR)
                sf.write(OUT / f"{idx:02d}_random_duplicate.wav", control_wave, SR)
    summary = {
        "status": "COMPLETE", "model_sha256": hashlib.sha256((MODEL / "model.safetensors").read_bytes()).hexdigest(),
        "frame_rate_hz": 12.5, "records": records,
        "interpretation": "Codec-level temporal-extension oracle; demonstrates whether local latent edits survive decoding, not whether TTS free-running output has correct phonetics.",
        "limitations": ["one-frame duplicate is an 80 ms intervention", "phone boundaries are real-speech annotations and are not transferable to generated timing", "suffix metric is alignment-compensated codec locality, not phonetic correctness"],
    }
    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
