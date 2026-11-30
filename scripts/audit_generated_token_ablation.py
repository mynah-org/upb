#!/usr/bin/env python3
"""Measure matched causal influence of text-token ablations during generation.

This is a native FlowLM diagnostic, not an acoustic evaluator.  The target
token, left context, or right context is replaced by the tokenizer's padding
embedding while prompt length, voice, seed, and generation settings remain
matched.  Hidden and sampled-latent trajectory differences are reported only
as internal alignment evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def locate_target(tokenizer, context: str, target: str) -> tuple[list[int], int, int]:
    full = tokenizer.encode(f"{context} {target} {context}")
    target_ids = tokenizer.encode(target)
    matches = [
        index
        for index in range(len(full) - len(target_ids) + 1)
        if full[index : index + len(target_ids)] == target_ids
    ]
    if len(matches) != 1:
        raise RuntimeError(f"ambiguous target tokenization: full={full}, target={target_ids}")
    start = matches[0]
    return full, start, start + len(target_ids)


def resample(trajectory: np.ndarray, points: int = 128) -> np.ndarray:
    if len(trajectory) == 0:
        return np.zeros((points, 0), dtype="float32")
    if len(trajectory) == 1:
        return np.repeat(trajectory, points, axis=0)
    old = np.linspace(0.0, 1.0, len(trajectory))
    new = np.linspace(0.0, 1.0, points)
    return np.stack([np.interp(new, old, trajectory[:, d]) for d in range(trajectory.shape[1])], axis=1)


def difference_curve(base: np.ndarray, ablated: np.ndarray) -> np.ndarray:
    left = resample(base.astype("float32"))
    right = resample(ablated.astype("float32"))
    both = np.concatenate([left, right], axis=0)
    scale = both.std(axis=0, keepdims=True) + 1e-6
    return np.linalg.norm((left - right) / scale, axis=1)


def summarize(curve: np.ndarray) -> dict:
    total = float(curve.sum() + 1e-12)
    width = max(1, len(curve) // 10)
    window = np.convolve(curve, np.ones(width), mode="valid")
    start = int(np.argmax(window))
    return {
        "total": total,
        "mean": float(curve.mean()),
        "max_10pct_fraction": float(window[start] / total),
        "max_window_start_fraction": float(start / len(curve)),
        "peak_fraction": float(np.argmax(curve) / len(curve)),
        "prefix_quarter_fraction": float(curve[: len(curve) // 4].sum() / total),
        "middle_half_fraction": float(curve[len(curve) // 4 : 3 * len(curve) // 4].sum() / total),
        "suffix_quarter_fraction": float(curve[3 * len(curve) // 4 :].sum() / total),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--voice", action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contexts", nargs="+", default=["t", "b"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 29])
    parser.add_argument("--expected-model-sha256")
    args = parser.parse_args()

    config = args.config.expanduser().absolute()
    model_path = config.parent / "model.safetensors"
    model_hash = sha256(model_path)
    if args.expected_model_sha256 and model_hash != args.expected_model_sha256:
        raise RuntimeError(f"model hash mismatch: {model_hash} != {args.expected_model_sha256}")
    pocket_root = os.environ.get("UPB_POCKET")
    if pocket_root:
        sys.path.insert(0, pocket_root)
    from pocket_tts import TTSModel

    previous_cwd = Path.cwd()
    os.chdir(config.parent)
    try:
        model = TTSModel.load_model(config=str(config)).eval()
    finally:
        os.chdir(previous_cwd)
    manifest = json.loads(args.manifest.read_text())["conditions"]
    voices = {label: Path(path).expanduser().absolute() for label, path in args.voice}
    original_prepare = model.flow_lm.conditioner.prepare
    capture = {"hidden": [], "latent": [], "eos": []}
    local = types.SimpleNamespace(enabled=False)

    def hidden_hook(_module, _inputs, output):
        if local.enabled:
            capture["hidden"].append(output[0, -1].detach().float().cpu().numpy())

    hook = model.flow_lm.out_norm.register_forward_hook(hidden_hook)
    original_run = model._run_flow_lm

    def wrapped_run(self, model_state, text_tokens=None, backbone_input_latents=None, audio_conditioning=None):
        generation_frame = backbone_input_latents is not None and backbone_input_latents.shape[1] > 0
        previous = local.enabled
        local.enabled = generation_frame
        try:
            result = original_run(model_state, text_tokens, backbone_input_latents, audio_conditioning)
            if generation_frame:
                capture["latent"].append(result[0][0, 0].detach().float().cpu().numpy())
                capture["eos"].append(bool(result[1].item()))
            return result
        finally:
            local.enabled = previous

    model._run_flow_lm = types.MethodType(wrapped_run, model)
    records = []
    started = time.time()
    for voice_label, voice_path in voices.items():
        state = model.get_state_for_audio_prompt(str(voice_path), truncate=True)
        for context in args.contexts:
            for target in ["a", "i"]:
                text = f"{context} {target} {context}"
                full_tokens, target_start, target_end = locate_target(
                    model.flow_lm.conditioner.tokenizer, context, target
                )
                spans = {
                    "baseline": None,
                    "target": (target_start, target_end),
                    "left_context": (0, target_start),
                    "right_context": (target_end, len(full_tokens)),
                }
                for seed in args.seeds:
                    trajectories = {}
                    eos = {}
                    for variant, span in spans.items():
                        tokens = torch.tensor([full_tokens], dtype=torch.int64, device=model.flow_lm.device)
                        if span is not None:
                            start, end = span
                            if start == end:
                                raise RuntimeError(f"empty ablation span for {variant}: {full_tokens}")
                            tokens[:, start:end] = model.flow_lm.conditioner.embed.num_embeddings - 1

                        def custom_prepare(_text, _tokens=tokens):
                            return _tokens

                        model.flow_lm.conditioner.prepare = custom_prepare
                        capture["hidden"] = []
                        capture["latent"] = []
                        capture["eos"] = []
                        torch.manual_seed(int(seed))
                        model.generate_audio(
                            state,
                            text,
                            max_tokens=manifest["max_tokens"],
                            frames_after_eos=manifest["frames_after_eos"],
                            copy_state=True,
                        )
                        trajectories[variant] = {
                            "hidden": np.asarray(capture["hidden"], dtype="float32"),
                            "latent": np.asarray(capture["latent"], dtype="float32"),
                        }
                        eos[variant] = [index for index, value in enumerate(capture["eos"]) if value]
                    model.flow_lm.conditioner.prepare = original_prepare
                    effects = {}
                    for variant in ["target", "left_context", "right_context"]:
                        effects[variant] = {
                            "hidden": summarize(difference_curve(trajectories["baseline"]["hidden"], trajectories[variant]["hidden"])),
                            "latent": summarize(difference_curve(trajectories["baseline"]["latent"], trajectories[variant]["latent"])),
                        }
                    records.append(
                        {
                            "voice": voice_label,
                            "context": context,
                            "target": target,
                            "seed": int(seed),
                            "text": text,
                            "tokens": full_tokens,
                            "target_span": [target_start, target_end],
                            "frames": {variant: int(len(value["hidden"])) for variant, value in trajectories.items()},
                            "eos_frames": eos,
                            "effects_vs_baseline": effects,
                        }
                    )
    hook.remove()
    model.flow_lm.conditioner.prepare = original_prepare

    def median(path):
        values = []
        for record in records:
            value = record
            for part in path.split("."):
                value = value[part]
            values.append(value)
        return float(np.median(values)) if values else None

    result = {
        "status": "TOKEN_ABLATION_DIAGNOSTIC",
        "experiment": "generated_token_ablation",
        "hypothesis": "If generated internal state is text-target aligned, ablating the target token should produce more temporally concentrated trajectory change than ablating either repeated context token.",
        "interpretation_contract": "This compares internal causal influence only; it is not evidence of local decoded acoustic realization or compositional phonetic learning.",
        "model": {"config_filename": config.name, "model_sha256": model_hash},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__},
        "conditions": {"contexts": args.contexts, "targets": ["a", "i"], "seeds": args.seeds, "max_tokens": manifest["max_tokens"], "frames_after_eos": manifest["frames_after_eos"]},
        "records": records,
        "summary": {
            "records": len(records),
            "median_target_hidden_max10pct_fraction": median("effects_vs_baseline.target.hidden.max_10pct_fraction"),
            "median_left_hidden_max10pct_fraction": median("effects_vs_baseline.left_context.hidden.max_10pct_fraction"),
            "median_right_hidden_max10pct_fraction": median("effects_vs_baseline.right_context.hidden.max_10pct_fraction"),
            "median_target_latent_max10pct_fraction": median("effects_vs_baseline.target.latent.max_10pct_fraction"),
            "median_left_latent_max10pct_fraction": median("effects_vs_baseline.left_context.latent.max_10pct_fraction"),
            "median_right_latent_max10pct_fraction": median("effects_vs_baseline.right_context.latent.max_10pct_fraction"),
            "median_target_hidden_peak_fraction": median("effects_vs_baseline.target.hidden.peak_fraction"),
            "median_left_hidden_peak_fraction": median("effects_vs_baseline.left_context.hidden.peak_fraction"),
            "median_right_hidden_peak_fraction": median("effects_vs_baseline.right_context.hidden.peak_fraction"),
            "elapsed_s": time.time() - started,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
