#!/usr/bin/env python3
"""Inference evaluation of P3 residual packs on held-out IPA contrasts."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import scipy.io.wavfile
import safetensors.torch
import torch

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts import TTSModel  # noqa: E402
from pocket_tts.models.text_chunking import prepare_text_prompt  # noqa: E402

ROOT = Path("/root/upb-remote")
MODEL_DIR = ROOT / "hf_v3"
OUT = ROOT / "artifacts/p3_eval"
VOICE = ROOT / "voices/alba-mackenna/casual.wav"
CASES = [
    ("es", "es_perro", "pˈero", "Spanish trill"),
    ("es", "es_pero", "pˌeɾo", "Spanish tap"),
    ("es", "es_guitarra", "ɡitˈara", "Spanish trill"),
    ("es", "es_cara", "ˈkaɾa", "Spanish tap"),
    ("it", "it_r_carrier", "aˈra", "Italian rhotic carrier"),
    ("it", "it_tap_carrier", "aˈɾa", "Italian tap-like negative control"),
]


def route_mask(model, text: str) -> torch.Tensor:
    prepared, _ = prepare_text_prompt(text, model.pad_with_spaces_for_short_inputs, model.remove_semicolons, model.append_terminal_punctuation, model.capitalize_first_letter, model.replace_characters)
    enc = model.flow_lm.conditioner.tokenizer.tokenizer.encode(prepared)
    m = torch.zeros(len(enc.ids), dtype=torch.bool)
    spans = [(i, i + 1) for i, ch in enumerate(prepared) if ch == "r"]
    for j, (a, b) in enumerate(enc.offsets):
        m[j] = any(a < end and b > start for start, end in spans)
    return m


def generate(model, state, text, residual=None, seed=11, path=None):
    cond = model.flow_lm.conditioner
    original = cond.forward
    mask = route_mask(model, text)

    def routed(tokens):
        y = original(tokens)
        if residual is None or y.shape[1] == 0:
            return y
        if y.shape[1] != mask.numel():
            raise RuntimeError(f"route length {mask.numel()} != prepared length {y.shape[1]}")
        return y + mask.to(y.device, y.dtype)[None, :, None] * residual.to(y)[None, None, :]

    cond.forward = routed
    try:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        audio = model.generate_audio(state, text, frames_after_eos=3, copy_state=True)
        x = audio.detach().float().cpu().reshape(-1)
        if path is not None: scipy.io.wavfile.write(str(path), model.sample_rate, x.numpy())
        return x
    finally:
        cond.forward = original


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); os.chdir(MODEL_DIR)
    model = TTSModel.load_model(config="model.yaml").to("cuda").eval()
    state = model.get_state_for_audio_prompt(str(VOICE))
    packs = {"baseline": None, "es_specific": safetensors.torch.load_file(str(ROOT / "artifacts/p3_residual/es_specific_100/residual.safetensors"))["residual"].cuda(), "shared_es_it": safetensors.torch.load_file(str(ROOT / "artifacts/p3_residual/shared_es_it_100/residual.safetensors"))["residual"].cuda()}
    records=[]
    for lang, cid, text, desc in CASES:
        for seed in (11,29):
            base = generate(model,state,text,None,seed)
            for pack_name,resid in packs.items():
                active = pack_name == "shared_es_it" or (pack_name == "es_specific" and lang == "es")
                x = generate(model,state,text,resid if active else None,seed,OUT/f"{cid}_s{seed}_{pack_name}.wav")
                records.append({"language":lang,"case":cid,"ipa":text,"description":desc,"seed":seed,"pack":pack_name,"active":active,"samples":int(x.numel()),"duration_s":float(x.numel()/model.sample_rate),"baseline_duration_s":float(base.numel()/model.sample_rate),"max_abs_diff":float((x[:min(len(x),len(base))]-base[:min(len(x),len(base))]).abs().max()),"exact_equal":bool(torch.equal(x,base))})
    (OUT/"results.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(records,ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
