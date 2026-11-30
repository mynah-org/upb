#!/usr/bin/env python3
"""Free-running exploratory probe for Phase 4 word-band residuals."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import scipy.io.wavfile
import safetensors.torch
import torch

sys.path.insert(0, "/root/upb-pocket-tts")
sys.path.insert(0, "/root/upb-remote/.work/upb-remote")
from pocket_tts import TTSModel  # noqa: E402
from train_phase4_wordband import route_for_words  # noqa: E402

ROOT = Path("/root/upb-remote")
MODEL_DIR = ROOT / "hf_v3"
OUT = ROOT / "artifacts/phase4_wordband_eval"
VOICE = ROOT / "voices/alba-mackenna/casual.wav"


def load_case() -> tuple[str, str]:
    for split in ("test", "dev"):
        for line in (ROOT / "datasets/microcorpus" / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["language"] == "it" and "ː" in row["ipa"]:
                return row["ipa"], row["transcript_original"]
    raise RuntimeError("no Italian length-marked test row")


def generate(model, state, text: str, residual: torch.Tensor | None, seed: int, path: Path) -> torch.Tensor:
    conditioner = model.flow_lm.conditioner
    original = conditioner.forward
    target_indexes = {i for i, word in enumerate(text.split()) if "ː" in word}
    route = route_for_words(conditioner.tokenizer, text, target_indexes).cuda()

    def routed(tokens):
        y = original(tokens)
        if residual is None or tokens.shape[1] == 0:
            return y
        return y + route[: tokens.shape[1]][None, :, None].to(y.dtype) * residual[None, None, :]

    conditioner.forward = routed
    try:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        audio = model.generate_audio(state, text, frames_after_eos=3, copy_state=True).detach().float().cpu().reshape(-1)
        scipy.io.wavfile.write(str(path), model.sample_rate, audio.numpy())
        return audio
    finally:
        conditioner.forward = original


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(MODEL_DIR)
    model = TTSModel.load_model(config="model.yaml").to("cuda").eval()
    state = model.get_state_for_audio_prompt(str(VOICE))
    text, transcript = load_case()
    packs = {"global_alpha1": None, "local_wordband_alpha4": safetensors.torch.load_file(str(ROOT / "artifacts/phase4_wordband/local_wordband_alpha4/residual.safetensors"))["residual"].cuda()}
    records = []
    for name, residual in packs.items():
        for seed in (11, 29):
            base = generate(model, state, text, None, seed, OUT / f"{name}_s{seed}_base.wav")
            out = generate(model, state, text, residual, seed, OUT / f"{name}_s{seed}_adapted.wav") if residual is not None else base
            n = min(len(base), len(out))
            records.append({"pack": name, "seed": seed, "ipa": text, "transcript": transcript, "baseline_duration_s": len(base) / model.sample_rate, "adapted_duration_s": len(out) / model.sample_rate, "mean_abs_diff": float((base[:n] - out[:n]).abs().mean()), "max_abs_diff": float((base[:n] - out[:n]).abs().max()), "active_words": [i for i, w in enumerate(text.split()) if "ː" in w], "interpretation": "free-running exploratory output; no phone-level promotion metric"})
    (OUT / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
