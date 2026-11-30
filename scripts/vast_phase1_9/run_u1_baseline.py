#!/usr/bin/env python3
"""Deterministic direct-IPA U0/U1 probe for the Mixed23 v3-wip checkpoint.

This deliberately uses the official Pocket-TTS inference implementation.  It
does not claim that token or waveform differences are phonetic correctness.
Every attempted item receives a JSON record, including failures.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import scipy.io.wavfile
import torch

UPSTREAM = Path("/root/upb-pocket-tts")
MODEL_DIR = Path("/root/upb-remote/hf_v3")
OUT = Path("/root/upb-remote/artifacts/u1_baseline")
VOICES = [
    Path("/root/upb-remote/voices/alba-mackenna/casual.wav"),
    Path("/root/upb-remote/voices/alba-mackenna/announcer.wav"),
]

sys.path.insert(0, str(UPSTREAM))
from pocket_tts import TTSModel  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


CASES = [
    {"id": "carrier_trill", "ipa": "aˈra", "target": "trill", "language": "es", "meaning": "carrier"},
    {"id": "carrier_tap", "ipa": "aˈɾa", "target": "tap", "language": "es", "meaning": "carrier"},
    {"id": "initial_trill", "ipa": "ˈra", "target": "trill", "language": "es", "meaning": "carrier"},
    {"id": "initial_tap", "ipa": "ˈɾa", "target": "tap", "language": "es", "meaning": "carrier"},
    {"id": "pero_tap", "ipa": "ˈpeɾo", "target": "tap", "language": "es", "meaning": "pero"},
    {"id": "perro_trill", "ipa": "ˈpero", "target": "trill", "language": "es", "meaning": "perro"},
    {"id": "guitarra_trill", "ipa": "ɡiˈtara", "target": "trill", "language": "es", "meaning": "guitarra"},
    {"id": "cara_tap", "ipa": "ˈkaɾa", "target": "tap", "language": "es", "meaning": "cara"},
    {"id": "italian_r", "ipa": "ˈara", "target": "rhotic", "language": "it", "meaning": "carrier"},
    {"id": "czech_r_caron", "ipa": "ˈr̝a", "target": "r-caron", "language": "cs", "meaning": "carrier"},
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for p in (MODEL_DIR / "model.safetensors", MODEL_DIR / "tokenizer.json", MODEL_DIR / "manifest.json"):
        print("hash", p.name, sha256(p))
    with (MODEL_DIR / "manifest.json").open() as f:
        manifest = json.load(f)

    print("loading official model")
    os.chdir(MODEL_DIR)
    model = TTSModel.load_model(config="model.yaml").to("cuda").eval()
    tokenizer = model.flow_lm.conditioner.tokenizer
    token_rows = []
    for case in CASES:
        ids = tokenizer.encode(case["ipa"])
        token_rows.append({**case, "token_ids": ids, "decoded": tokenizer.decode(ids), "n_tokens": len(ids)})
    (OUT / "tokenization.json").write_text(json.dumps(token_rows, ensure_ascii=False, indent=2) + "\n")

    # States are held fixed per voice across all phonetic interventions.
    states = {}
    for voice in VOICES:
        t0 = time.time()
        states[str(voice)] = model.get_state_for_audio_prompt(str(voice))
        print("voice_state", voice, round(time.time() - t0, 3))

    records = []
    for voice_idx, voice in enumerate(VOICES):
        state = states[str(voice)]
        for seed in (11, 29, 47):
            for case in CASES:
                rec = {
                    "case_id": case["id"], "ipa": case["ipa"], "target": case["target"],
                    "language": case["language"], "meaning": case["meaning"], "seed": seed,
                    "voice": str(voice), "voice_sha256": sha256(voice), "model_sha256": sha256(MODEL_DIR / "model.safetensors"),
                    "inference": {"loader": "official-pocket-tts", "frames_after_eos": 3, "device": str(model.device)},
                }
                out = OUT / f"{voice_idx:02d}_{seed:02d}_{case['id']}.wav"
                try:
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)
                        torch.cuda.reset_peak_memory_stats()
                    t0 = time.time()
                    audio = model.generate_audio(state, case["ipa"], frames_after_eos=3, copy_state=True)
                    audio_cpu = audio.detach().float().cpu().reshape(-1)
                    scipy.io.wavfile.write(str(out), model.sample_rate, audio_cpu.numpy())
                    rec.update({
                        "status": "OK", "wav": str(out), "samples": int(audio_cpu.numel()),
                        "duration_s": float(audio_cpu.numel() / model.sample_rate),
                        "elapsed_s": time.time() - t0,
                        "peak_cuda_allocated": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
                    })
                except Exception as exc:  # preserve attempted-item denominator
                    rec.update({"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)})
                records.append(rec)
                print(rec["status"], voice_idx, seed, case["id"], rec.get("duration_s", "-"), flush=True)

    result = {
        "status": "COMPLETE", "checkpoint": str(MODEL_DIR), "manifest": manifest,
        "model_sha256": sha256(MODEL_DIR / "model.safetensors"), "tokenizer_sha256": sha256(MODEL_DIR / "tokenizer.json"),
        "records": records,
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("records", len(records), "ok", sum(r["status"] == "OK" for r in records))


if __name__ == "__main__":
    main()
