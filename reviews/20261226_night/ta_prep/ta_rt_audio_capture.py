#!/usr/bin/env python3
"""Tamil codec round-trip capture (adapted from the ka rt_audio_capture.py
pattern, reviews/20261225_phonetic). Selects ta utterances containing >=1
RET/TWIN token in the primary families {stop_voiceless, approximant,
lateral} from ta_tokens_real.jsonl, resolves audio via the donor/dev
manifests (filename -> audio), round-trips through Mimi encode/decode with
the same checkpoint lineage as the ka RT tier (verified sha256), and writes
{filename}.wav plus RT_AUDIO_RECEIPT.json. The ta extractor then runs on
RT manifests (audio swapped, text/ids unchanged) for the codec tier.

usage: ta_rt_audio_capture.py CKPT MODEL_DIR POCKET_ROOT PHONEME_ROOT
       CPE_ROOT TOKENS_JSONL DONOR_JSONL DEV_JSONL OUT_DIR CAP [device]
"""
import hashlib
import json
import os
import sys
from pathlib import Path

FAMILIES = {"stop_voiceless", "approximant", "lateral"}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    (ckpt, model_dir, pocket_root, phoneme_root, cpe_root,
     tokens_p, donor_p, dev_p, out_dir) = sys.argv[1:10]
    cap = int(sys.argv[10]) if len(sys.argv) > 10 else 400
    device = sys.argv[11] if len(sys.argv) > 11 else "cpu"
    for p in (pocket_root, phoneme_root, cpe_root):
        sys.path.insert(0, os.path.abspath(p))
    import numpy as np
    import soundfile as sf
    import torch
    from hybrid.tts.phonemes import batch as serving
    from pocket_tts.data.audio import audio_read
    from pocket_tts.data.audio_utils import convert_audio
    from pocket_tts.modules.stateful_module import init_states

    want = set()
    for line in open(tokens_p):
        if not line.strip():
            continue
        r = json.loads(line)
        if (r.get("source") == "ta" and r.get("family") in FAMILIES
                and r.get("cls") in ("RET", "TWIN")):
            want.add(r["filename"])
    audio = {}
    for man_p in (donor_p, dev_p):
        for line in open(man_p):
            if line.strip():
                mr = json.loads(line)
                audio[mr["filename"]] = mr["audio"]
    keys = sorted(w for w in want if w in audio)[:cap]
    print(f"selected {len(keys)} utterances (cap {cap})", flush=True)

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ms = ck.get("model") or ck.get("ema") or ck
    flow_state = {}
    for k, v in ms.items():
        kk = k.removeprefix("model.")
        if kk.startswith("flow_lm."):
            flow_state[kk.removeprefix("flow_lm.")] = v
    n_bins = int(flow_state["conditioner.embed.weight"].shape[0]) - 1
    tts = serving.PhonemeBatchTTS.load(
        model_dir, device=device,
        tokenizer=os.path.join(model_dir, "tokenizer.json"), n_bins=n_bins,
        temp=0.3, cfg=2.0, eos_threshold=-1.0, eos_countdown=1,
        n_steps=1, max_frames=375, voice_sec=5.0)
    fl = tts.flow
    os.makedirs(out_dir, exist_ok=True)
    failures = []
    for i, key in enumerate(keys):
        src = Path(audio[key])
        if not src.exists():
            failures.append({"key": key, "error": "missing_src"})
            continue
        try:
            wav, sr = audio_read(str(src))
        except Exception:
            x, sr = sf.read(str(src), dtype="float32", always_2d=True)
            wav = torch.from_numpy(x.T.copy())
        wav = wav.mean(0, keepdim=True) if wav.dim() == 2 else wav[None]
        wav = convert_audio(wav, sr, tts.sr, 1)
        x = wav[None].to(fl.bos_emb.device).float()
        with torch.no_grad():
            lat = tts.mimi.encode_to_latent(x)
            state = init_states(tts.mimi, batch_size=1, sequence_length=10000)
            dec = tts.mimi.decode_from_latent(lat, state)
        out = dec[0].float().cpu().numpy()
        if out.ndim == 2:
            out = out.mean(0)
        dst = Path(out_dir) / f"{key}.wav"
        sf.write(str(dst), out, tts.sr, subtype="FLOAT")
        if i % 50 == 0:
            print(f"rt {i} {key} len {len(out)}", flush=True)
    receipt = {
        "schema": "upb-rt-audio/1-ta",
        "checkpoint_sha256": sha256_file(ckpt),
        "tokens_sha256": sha256_file(tokens_p),
        "donor_sha256": sha256_file(donor_p),
        "dev_sha256": sha256_file(dev_p),
        "families": sorted(FAMILIES),
        "n_selected": len(keys), "n_written": len(keys) - len(failures),
        "failures": failures, "device": device, "sample_rate": tts.sr,
    }
    with open(os.path.join(out_dir, "RT_AUDIO_RECEIPT.json"), "w") as fh:
        json.dump(receipt, fh, indent=1)
    print("WROTE", receipt["n_written"], "failures", len(failures))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
