#!/usr/bin/env python3
"""Inference-only local text-conditioning steering.

The intervention preserves the base token sequence and changes only one lookup
row in the prefill conditioning. This tests causal sensitivity, not phonetic
correctness. Zero and random-direction controls are included.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import scipy.io.wavfile
import torch

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts import TTSModel  # noqa: E402

MODEL_DIR = Path("/root/upb-remote/hf_v3")
OUT = Path("/root/upb-remote/artifacts/p1_steering")
VOICES = [
    Path("/root/upb-remote/voices/alba-mackenna/casual.wav"),
    Path("/root/upb-remote/voices/alba-mackenna/announcer.wav"),
]
CASES = [
    {"id": "rhotic", "base": "ˈra", "other": "ˈɾa", "target_index": 2, "dimension": "r_vs_tap"},
    {"id": "stress", "base": "ˈka", "other": "ˌka", "target_index": 1, "dimension": "primary_vs_secondary_stress"},
    {"id": "labialization", "base": "ka", "other": "kʷa", "target_index": 0, "dimension": "plain_vs_labialized"},
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_with_delta(model, state, text, pos, delta, seed, out_path):
    cond = model.flow_lm.conditioner
    original = cond.forward

    def steered(tokens):
        y = original(tokens).clone()
        # Generation calls the conditioner again with an empty token tensor
        # after prefill.  Only the non-empty prefill is eligible for routing.
        if y.shape[1] == 0:
            return y
        if pos >= y.shape[1]:
            raise RuntimeError(f"target position {pos} outside prepared length {y.shape[1]}")
        y[:, pos, :] += delta.to(y)
        return y

    cond.forward = steered
    try:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        t0 = time.time()
        audio = model.generate_audio(state, text, frames_after_eos=3, copy_state=True)
        x = audio.detach().float().cpu().reshape(-1)
        scipy.io.wavfile.write(str(out_path), model.sample_rate, x.numpy())
        return {"status": "OK", "samples": int(x.numel()), "duration_s": float(x.numel() / model.sample_rate), "elapsed_s": time.time() - t0}
    except Exception as exc:
        return {"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)}
    finally:
        cond.forward = original


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(MODEL_DIR)
    model = TTSModel.load_model(config="model.yaml").to("cuda").eval()
    tok = model.flow_lm.conditioner.tokenizer
    states = {str(v): model.get_state_for_audio_prompt(str(v)) for v in VOICES}
    records = []
    for case in CASES:
        base_ids = tok.encode(case["base"])
        other_ids = tok.encode(case["other"])
        pos = case["target_index"]
        if len(base_ids) != len(other_ids):
            raise RuntimeError(f"unequal token lengths: {case} {base_ids} {other_ids}")
        base_id, other_id = base_ids[pos], other_ids[pos]
        base_vec = model.flow_lm.conditioner.embed.weight[base_id].detach()
        other_vec = model.flow_lm.conditioner.embed.weight[other_id].detach()
        diff = other_vec - base_vec
        gen = torch.Generator(device=diff.device).manual_seed(20261129 + pos)
        random_dir = torch.randn(diff.shape, device=diff.device, dtype=diff.dtype, generator=gen)
        random_dir = random_dir / random_dir.norm().clamp_min(1e-8) * diff.norm()
        for vi, voice in enumerate(VOICES):
            state = states[str(voice)]
            for seed in (11, 29):
                # All variants retain the base text and only alter one prefill row.
                variants = [("base", torch.zeros_like(diff)), ("zero", torch.zeros_like(diff)), ("interp05", 0.5 * diff), ("interp10", diff), ("extra15", 1.5 * diff), ("random1", random_dir)]
                base_audio = None
                for label, delta in variants:
                    path = OUT / f"{case['id']}_v{vi}_s{seed}_{label}.wav"
                    rec = run_with_delta(model, state, case["base"], pos, delta, seed, path)
                    row = {"case": case, "voice": str(voice), "seed": seed, "variant": label, "base_token_ids": base_ids, "other_token_ids": other_ids, "target_position": pos, "base_token_id": base_id, "other_token_id": other_id, "delta_norm": float(delta.norm()), "wav": str(path), **rec}
                    records.append(row)
                    print(case["id"], vi, seed, label, rec.get("duration_s", "-"), flush=True)
    result = {"status": "COMPLETE", "model_sha256": sha256(MODEL_DIR / "model.safetensors"), "tokenizer_sha256": sha256(MODEL_DIR / "tokenizer.json"), "records": records, "notes": ["The intervention acts on one actual lookup-table row in the prepared prefill, while the base token sequence remains unchanged.", "This is a causal sensitivity probe, not a calibrated phonetic detector or a trained correction."]}
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
