#!/usr/bin/env python3
"""E05 generated-state oracle battery for the causal flow-conditioning path.

This deliberately uses oracle frame schedules only as a diagnostic. The
Allosaurus output is retained as exploratory metadata and is not a promotion
metric without independent generated-speech calibration.
"""
import json
import os
from pathlib import Path

import safetensors.torch
import soundfile as sf
import torch
from torch import nn

from allosaurus.app import read_recognizer

import sys
sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts import TTSModel

ROOT = Path("/root/upb-remote")
MODEL = ROOT / "hf_v3"
OUT = ROOT / "artifacts/phase7_generated_oracle"
VOICE = ROOT / "voices/alba-mackenna/casual.wav"


class DynamicFlow(nn.Module):
    def __init__(self, base, vec, controller):
        super().__init__()
        self.base, self.vec, self.controller = base, vec, controller

    def forward(self, cond, *args):
        if self.controller.active:
            cond = cond + self.controller.gain * self.vec.to(cond.device, cond.dtype)[None, :]
        return self.base(cond, *args)


def run(model, state, text, vec, schedule, gain, seed):
    controller = type("Controller", (), {})()
    controller.active, controller.gain = False, gain
    flow_orig = model.flow_lm.flow_net
    model.flow_lm.flow_net = DynamicFlow(flow_orig, vec, controller).to(model.device)
    original_step = model._run_flow_lm_and_increment_step
    frames = []
    generation_step = {"n": 0}

    @torch.no_grad()
    def wrapped(*args, **kwargs):
        backbone = kwargs.get("backbone_input_latents")
        text_tokens = kwargs.get("text_tokens")
        conditioning = kwargs.get("audio_conditioning")
        is_generation = backbone is not None and backbone.shape[1] == 1 and (text_tokens is None or text_tokens.shape[1] == 0) and (conditioning is None or conditioning.shape[1] == 0)
        controller.active = is_generation and generation_step["n"] in schedule
        out = original_step(*args, **kwargs)
        if is_generation:
            frames.append(out[0].detach().float().cpu().reshape(-1))
            generation_step["n"] += 1
        controller.active = False
        return out

    model._run_flow_lm_and_increment_step = wrapped
    try:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        audio = model.generate_audio(state, text, frames_after_eos=3, copy_state=True).detach().float().cpu().reshape(-1)
        return audio, torch.stack(frames) if frames else torch.empty(0, 32)
    finally:
        model._run_flow_lm_and_increment_step = original_step
        model.flow_lm.flow_net = flow_orig


def recognizer_output(recognizer, path):
    try:
        return {"status": "OK", "ipa_timestamp": recognizer.recognize(str(path), lang_id="ipa", timestamp=True)}
    except Exception as exc:
        return {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(MODEL)
    model = TTSModel.load_model(config="model.yaml").to("cuda").eval()
    state = model.get_state_for_audio_prompt(str(VOICE))
    vec = safetensors.torch.load_file(str(ROOT / "artifacts/phase6_dynamic_cap/long_cap_flow_condition_300/capability.safetensors"), device="cuda")["cap_long"]
    vec = vec / (vec.norm() + 1e-8)
    recognizer = read_recognizer()
    cases = [
        ("b_a_b", "b a b"),
        ("b_a_long_b", "b aː b"),
        ("m_a_m", "m a m"),
        ("m_a_long_m", "m aː m"),
    ]
    schedules = {"zero": set(), "early": {2}, "target": {3, 4}, "late": {7, 8}, "shuffled": {3, 7}}
    records = []
    for case_id, text in cases:
        for seed in (11, 29):
            base, base_lat = run(model, state, text, vec, set(), 0.0, seed)
            for sched_id, schedule in schedules.items():
                audio, lat = (base, base_lat) if sched_id == "zero" else run(model, state, text, vec, schedule, 1.0, seed)
                path = OUT / f"{case_id}_s{seed}_{sched_id}.wav"
                sf.write(path, audio.numpy(), model.sample_rate, subtype="PCM_16")
                n = min(base.numel(), audio.numel())
                diff = (audio[:n] - base[:n]).abs()
                frame_n = min(base_lat.shape[0], lat.shape[0])
                first = None
                if frame_n:
                    norms = (lat[:frame_n] - base_lat[:frame_n]).norm(dim=1)
                    nz = torch.where(norms > 1e-6)[0]
                    first = int(nz[0]) if len(nz) else None
                rec = {
                    "case": case_id, "ipa": text, "seed": seed, "schedule": sched_id,
                    "schedule_frames": sorted(schedule), "duration_s": audio.numel() / model.sample_rate,
                    "base_duration_s": base.numel() / model.sample_rate, "latent_frames": int(lat.shape[0]),
                    "first_changed_latent_frame": first,
                    "wave_l1_common_prefix": float(diff.mean()) if n else None,
                    "zero_schedule_bitwise_equal": bool(torch.equal(audio, base)) if sched_id == "zero" else None,
                }
                rec.update(recognizer_output(recognizer, path))
                records.append(rec)
    summary = {
        "status": "COMPLETE", "capability": "phase6 long_cap_flow_condition_300", "gain": 1.0,
        "records": records,
        "interpretation": "Generated-state oracle battery. Causal divergence and Allosaurus timestamps are exploratory; no phonetic promotion is claimed.",
        "limitations": ["schedule uses oracle frame indices", "Allosaurus is not calibrated for generated Beja quantity", "common-prefix waveform L1 is not a phonetic metric"],
    }
    (OUT / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
