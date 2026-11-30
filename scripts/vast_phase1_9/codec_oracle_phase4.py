#!/usr/bin/env python3
"""Paired Mimi encode/decode oracle for Phase 4.

This measures codec reconstruction only.  The corpus ``kind`` labels are used
to stratify paired records, not treated as independent acoustic ground truth.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.io.wavfile
import soundfile as sf
import torch

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts import TTSModel  # noqa: E402
from pocket_tts.data.audio_utils import convert_audio  # noqa: E402
from pocket_tts.modules.stateful_module import init_states  # noqa: E402

ROOT = Path("/root/upb-remote")
MODEL_DIR = ROOT / "hf_v3"
DATA = ROOT / "datasets/microcorpus"
OUT = ROOT / "artifacts/phase4_codec_oracle"
SR = 24000


def read_audio(path: str) -> np.ndarray:
    arr, sr = sf.read(path, dtype="float32")
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    tensor = torch.from_numpy(np.asarray(arr, dtype=np.float32))[None, :]
    return convert_audio(tensor, sr, SR, 1).clamp(-1, 1).numpy().reshape(-1)


def features(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))) if len(x) > 1 else 0.0)
    n = max(1, min(len(x), SR // 10))
    spec = np.abs(np.fft.rfft(x[:n] * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1 / SR)
    centroid = float((freqs * spec).sum() / max(spec.sum(), 1e-12))
    return {"rms": rms, "zcr": zcr, "spectral_centroid_hz": centroid}


def choose_rows() -> list[dict]:
    rows = []
    for split in ("train", "dev", "test"):
        for line in (DATA / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["language"] in {"es", "it"} and row["kind"] in {"trill", "tap"}:
                rows.append(row)
    # Fixed, small, balanced audit: labels stratify the report but do not prove
    # a phone-level acoustic contrast.
    chosen = []
    for language in ("es", "it"):
        for kind in ("trill", "tap"):
            pool = [r for r in rows if r["language"] == language and r["kind"] == kind]
            chosen.extend(pool[:2])
    return chosen


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(MODEL_DIR)
    model = TTSModel.load_model(config="model.yaml").to("cuda").eval()
    model.mimi.eval()
    records = []
    for idx, row in enumerate(choose_rows()):
        source = read_audio(row["audio"])
        x = torch.from_numpy(source)[None, None].cuda()
        with torch.no_grad():
            latent = model.mimi.encode_to_latent(x).float()
            # 24 kHz / (6*5*4) = 200 encoder frames/s; 200 / 12.5 = 16
            # decoder steps per latent frame.  Use the actual model ratio,
            # rather than treating the 80 ms latent interval as decoder steps.
            steps_per_latent = int(model.mimi.encoder_frame_rate / model.mimi.frame_rate)
            state = init_states(model.mimi, batch_size=1, sequence_length=latent.shape[1] * steps_per_latent + 256)
            restored = model.mimi.decode_from_latent(latent, state).detach().float().cpu().numpy().reshape(-1)
        restored = restored[: len(source)]
        n = min(len(source), len(restored))
        a, b = source[:n].astype(np.float64), restored[:n].astype(np.float64)
        err = a - b
        signal = float(np.sum(a * a) + 1e-12)
        mse = float(np.mean(err * err))
        snr = float(10 * np.log10(signal / (np.sum(err * err) + 1e-12)))
        rec = {
            "split": row["split"], "language": row["language"], "kind_label": row["kind"],
            "speaker": row["speaker"], "filename": row["filename"], "ipa": row["ipa"],
            "source": row["audio"], "source_sha256": hashlib.sha256(Path(row["audio"]).read_bytes()).hexdigest(),
            "source_samples": len(source), "latent_frames": int(latent.shape[1]),
            "frame_rate_hz": 12.5, "nominal_frame_ms": 80.0,
            "restored_samples_compared": n, "mse": mse, "snr_db": snr,
            "source_features": features(a), "restored_features": features(b),
            "codec_delay_note": "decoded output trimmed to source length; no phone boundary inferred",
            "interpretation": "paired codec reconstruction diagnostic; kind is not independent acoustic ground truth",
        }
        scipy.io.wavfile.write(str(OUT / f"{idx:02d}_{row['language']}_{row['kind']}_source.wav"), SR, source)
        scipy.io.wavfile.write(str(OUT / f"{idx:02d}_{row['language']}_{row['kind']}_restored.wav"), SR, b.astype(np.float32))
        records.append(rec)
        print(rec["language"], rec["kind_label"], rec["latent_frames"], round(snr, 2), flush=True)
    summary = {
        "status": "COMPLETE", "model_sha256": hashlib.sha256((MODEL_DIR / "model.safetensors").read_bytes()).hexdigest(),
        "sample_rate": SR, "frame_rate_hz": 12.5, "records": records,
        "limitations": ["small selected corpus", "no phone-level alignment", "labels are transcript/G2P-derived", "global reconstruction metrics cannot certify a phone contrast"],
    }
    (OUT / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
