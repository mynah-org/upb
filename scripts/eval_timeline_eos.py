#!/usr/bin/env python3
"""Held-out and free-running evaluation for explicit timeline conditioning."""
import json
import os
import sys
from functools import partial
from pathlib import Path

import safetensors.torch
import soundfile as sf
import torch
from torch import nn

try:
    from allosaurus.app import read_recognizer
except ModuleNotFoundError:
    read_recognizer = None

sys.path.insert(0, os.environ.get("UPB_POCKET", "/root/upb-pocket-tts"))
sys.path.insert(0, os.environ.get("UPB_RESEARCH", "/root/upb-remote/.work/upb-remote"))
from pocket_tts import TTSModel
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models
from timeline_eos_conditioner import TimelineConditioner, audio, cache, maps, timeline

ROOT = Path(os.environ.get("UPB_ROOT", "/root/upb-remote"))
MODEL = ROOT / "hf_v3"
DATA = Path(os.environ.get("UPB_TIMELINE_DATA", str(ROOT / "datasets/doreco_beja_quantity")))
COND_OUT = Path(os.environ.get("UPB_EOS_COND_OUT", str(ROOT / "artifacts/phase8_timeline_conditioner")))
OUT = Path(os.environ.get("UPB_TIMELINE_EVAL_OUT", str(ROOT / "artifacts/phase8_timeline_conditioner_eval")))
SHORT_XS = os.environ.get("UPB_TIMELINE_SHORT_XS", "a")
LONG_XS = os.environ.get("UPB_TIMELINE_LONG_XS", "a:")
SHORT_IPA = os.environ.get("UPB_TIMELINE_SHORT_IPA", "a")
LONG_IPA = os.environ.get("UPB_TIMELINE_LONG_IPA", "aː")
SR = 24000


class DynamicTimelineFlow(nn.Module):
    def __init__(self, base, plan):
        super().__init__(); self.base, self.plan, self.step = base, plan, 0

    def forward(self, cond, *args):
        if self.step < self.plan.shape[1]:
            cond = cond + self.plan[:, self.step, :].to(cond.device, cond.dtype)
        return self.base(cond, *args)


class DynamicEOS(nn.Module):
    def __init__(self, base, plan):
        super().__init__(); self.base, self.plan, self.step = base, plan, 0

    def forward(self, hidden):
        out = self.base(hidden)
        if self.step < self.plan.shape[1]:
            out = out + self.plan[:, self.step, :].to(out.device, out.dtype)
        return out


def free_run(model, state, text, plan, eos_plan, seed):
    base_flow = model.flow_lm.flow_net
    base_eos = model.flow_lm.out_eos
    wrapper = DynamicTimelineFlow(base_flow, plan)
    eos_wrapper = DynamicEOS(base_eos, eos_plan)
    model.flow_lm.flow_net = wrapper.to(model.device)
    model.flow_lm.out_eos = eos_wrapper.to(model.device)
    original = model._run_flow_lm_and_increment_step
    latents = []

    @torch.no_grad()
    def wrapped(*args, **kwargs):
        bb = kwargs.get("backbone_input_latents"); tt = kwargs.get("text_tokens"); ac = kwargs.get("audio_conditioning")
        is_gen = bb is not None and bb.shape[1] == 1 and (tt is None or tt.shape[1] == 0) and (ac is None or ac.shape[1] == 0)
        if is_gen:
            wrapper.step = len(latents)
            eos_wrapper.step = len(latents)
        out = original(*args, **kwargs)
        if is_gen: latents.append(out[0].detach().float().cpu().reshape(-1))
        return out

    model._run_flow_lm_and_increment_step = wrapped
    try:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        wave = model.generate_audio(state, text, frames_after_eos=3, copy_state=True).detach().float().cpu().reshape(-1)
        return wave, torch.stack(latents) if latents else torch.empty(0, 32)
    finally:
        model._run_flow_lm_and_increment_step = original
        model.flow_lm.flow_net = base_flow
        model.flow_lm.out_eos = base_eos


def score_teacher_forced(arm, train_model, examples, device, gain):
    vals = []; target_vals = []
    for ex in examples:
        lat = ex["lat"].to(device); voice = ex["voice"].to(device); tokens = [ex["tokens"].to(device)]
        norm = (lat - train_model.flow_lm.emb_mean) / train_model.flow_lm.emb_std
        with torch.no_grad(): z = train_model.backbone_z(train_model.flow_lm, norm, tokens, voice, torch.tensor([voice.shape[1]], device=device), cfg_dropout=False)
        feat = {k: v[None].to(device) for k, v in ex["feat"].items()}
        with torch.no_grad():
            flow_delta, _ = arm(feat)
            delta = gain * flow_delta * feat["target"][..., None]
            zc = z + delta
        valid = torch.ones(norm.shape[:2], dtype=torch.bool, device=device)
        noise = torch.zeros_like(norm[valid])
        base_values, _, _ = train_model.flow.loss(partial(train_model.flow_lm.flow_net, z[valid]), noise, norm[valid])
        active_values, _, _ = train_model.flow.loss(partial(train_model.flow_lm.flow_net, zc[valid]), noise, norm[valid])
        weights = 1 + 7 * feat["target"][0]
        vals.append((float((active_values * weights[valid[0]]).sum() / weights[valid[0]].sum()), float((base_values * weights[valid[0]]).sum() / weights[valid[0]].sum())))
        mask = feat["target"][0][valid[0]] > 0
        target_vals.append((float(active_values[mask].mean()), float(base_values[mask].mean())))
    return {"n": len(vals), "weighted_active": sum(x[0] for x in vals) / len(vals), "weighted_base": sum(x[1] for x in vals) / len(vals), "target_active": sum(x[0] for x in target_vals) / len(target_vals), "target_base": sum(x[1] for x in target_vals) / len(target_vals)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (DATA / "metadata_fullphones.jsonl").read_text().splitlines()]
    atomic_to_id, base_to_id = maps(rows)
    train_rows = [r for r in rows if r["split"] == "train"]; test_rows = [r for r in rows if r["split"] == "test"]
    device = torch.device("cuda"); os.chdir(MODEL)
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path("/tmp/upb-p8-eval"), batch_size=1, grad_accum_steps=1, max_steps=1, compile=False, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    train_model, mimi, _ = build_models(args); train_model, mimi = train_model.to(device).eval(), mimi.to(device).eval()
    train = cache(train_rows, mimi, train_model, atomic_to_id, base_to_id, device); test = cache(test_rows, mimi, train_model, atomic_to_id, base_to_id, device)
    infer = TTSModel.load_model(config="model.yaml").to(device).eval(); state = infer.get_state_for_audio_prompt(str(ROOT / "voices/alba-mackenna/casual.wav")); recognizer = read_recognizer() if read_recognizer is not None else None
    gain = float(os.environ.get("UPB_TIMELINE_GAIN", "1.0"))
    result = {"status": "COMPLETE", "gain": gain, "backbone_frozen_during_training": True, "arms": {}}
    for factorized, name in ((False, "atomic"), (True, "factorized")):
        n_ids = (len(base_to_id) if factorized else len(atomic_to_id)) + 2
        arm = TimelineConditioner(n_ids, factorized).to(device)
        suffix = os.environ.get("UPB_TIMELINE_CK_SUFFIX", "800")
        ck = COND_OUT / f"{name}_{suffix}.safetensors"
        arm.load_state_dict(safetensors.torch.load_file(str(ck), device="cuda")); arm.eval()
        teacher = score_teacher_forced(arm, train_model, test, device, gain)
        arm_records = []
        for cid, text, target_dur, target_xs in (("short", f"b {SHORT_IPA} b", 0.28, SHORT_XS), ("long", f"b {LONG_IPA} b", 0.56, LONG_XS)):
            plan_row = {"phones": [{"xsampa": "b", "start_s": 0.0, "end_s": 0.28}, {"xsampa": target_xs, "start_s": 0.28, "end_s": 0.28 + target_dur}, {"xsampa": "b", "start_s": 0.28 + target_dur, "end_s": 0.70 + target_dur}]}
            feat = timeline(plan_row, atomic_to_id, base_to_id, 32)
            flow_plan, eos_plan = arm({k: v[None].to(device) for k, v in feat.items()})
            plan = gain * flow_plan * feat["target"][None, :, None].to(device)
            eos_plan = gain * eos_plan
            for seed in (11, 29):
                torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                base = infer.generate_audio(state, text, frames_after_eos=3, copy_state=True).detach().float().cpu().reshape(-1)
                active, active_lat = free_run(infer, state, text, plan, eos_plan, seed)
                base_lat = torch.empty(0, 32)
                path = OUT / f"{name}_{cid}_s{seed}.wav"; sf.write(path, active.numpy(), infer.sample_rate, subtype="PCM_16")
                n = min(len(base), len(active)); diff = (base[:n] - active[:n]).abs()
                rec = {"case": cid, "ipa": text, "seed": seed, "duration_s": len(active) / infer.sample_rate, "base_duration_s": len(base) / infer.sample_rate, "wave_l1": float(diff.mean()) if n else None, "latent_frames": int(active_lat.shape[0])}
                if recognizer is not None:
                    try: rec["allosaurus_timestamp"] = recognizer.recognize(str(path), lang_id="ipa", timestamp=True)
                    except Exception as exc: rec["allosaurus_error"] = f"{type(exc).__name__}: {exc}"
                else:
                    rec["allosaurus_error"] = "optional dependency unavailable; duration/waveform diagnostics retained"
                arm_records.append(rec)
        result["arms"][name] = {"heldout_teacher_forced": teacher, "free_running": arm_records, "checkpoint": str(ck)}
    result["interpretation"] = "Explicit text-derived timeline diagnostic; held-out flow deltas and trajectory changes are not phonetic promotion without calibrated generated-speech evaluation."
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
