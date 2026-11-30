#!/usr/bin/env python3
"""Capture paired Pocket flow hidden trajectories and EOS decisions.

This is an architecture diagnostic.  Hidden-state divergence is not acoustic
phonetic evidence; it is used only to test whether text-conditioned generation
is internally localized before decoded-audio evaluation.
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
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_curve(left: np.ndarray, right: np.ndarray, points: int = 128) -> np.ndarray:
    grid_left = np.linspace(0.0, 1.0, len(left))
    grid_right = np.linspace(0.0, 1.0, len(right))
    grid = np.linspace(0.0, 1.0, points)
    left_i = np.stack([np.interp(grid, grid_left, left[:, column]) for column in range(left.shape[1])], axis=1)
    right_i = np.stack([np.interp(grid, grid_right, right[:, column]) for column in range(right.shape[1])], axis=1)
    both = np.concatenate([left_i, right_i], axis=0)
    mean = both.mean(axis=0, keepdims=True)
    scale = both.std(axis=0, keepdims=True) + 1e-6
    return np.linalg.norm((left_i - mean) / scale - (right_i - mean) / scale, axis=1)


def curve_summary(curve: np.ndarray) -> dict:
    total = float(curve.sum() + 1e-12)
    window = max(1, len(curve) // 10)
    sums = np.convolve(curve, np.ones(window), mode="valid")
    start = int(np.argmax(sums))
    return {
        "total_distance": total,
        "max_10pct_distance_fraction": float(sums[start] / total),
        "max_window_start_fraction": float(start / len(curve)),
        "max_window_end_fraction": float((start + window) / len(curve)),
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
    voice_paths = {label: Path(path).expanduser().absolute() for label, path in args.voice}
    manifest = json.loads(args.manifest.read_text())
    conditions = manifest["conditions"]
    capture = {"enabled": False, "hidden": [], "eos": []}

    def hook(_module, _inputs, output):
        if capture["enabled"]:
            tensor = output[0, -1].detach().float().cpu().numpy()
            capture["hidden"].append(tensor)

    hook_handle = model.flow_lm.out_norm.register_forward_hook(hook)
    original_run = model._run_flow_lm

    def wrapped_run(self, model_state, text_tokens=None, backbone_input_latents=None, audio_conditioning=None):
        generation_frame = backbone_input_latents is not None and backbone_input_latents.shape[1] > 0
        previous = capture["enabled"]
        capture["enabled"] = generation_frame
        try:
            result = original_run(model_state, text_tokens, backbone_input_latents, audio_conditioning)
            if generation_frame:
                capture["eos"].append(bool(result[1].item()))
            return result
        finally:
            capture["enabled"] = previous

    model._run_flow_lm = types.MethodType(wrapped_run, model)
    started = time.time()
    records = []
    for voice in args.voice:
        label = voice[0]
        state = model.get_state_for_audio_prompt(str(voice_paths[label]), truncate=True)
        for context in conditions["contexts"]:
            for target in conditions["targets"]:
                for seed in conditions["seeds"]:
                    capture["hidden"] = []
                    capture["eos"] = []
                    torch.manual_seed(int(seed))
                    text = f"{context} {target} {context}"
                    model.generate_audio(state, text, max_tokens=conditions["max_tokens"], frames_after_eos=conditions["frames_after_eos"], copy_state=True)
                    hidden = np.asarray(capture["hidden"], dtype="float32")
                    records.append({"voice": label, "context": context, "target": target, "seed": int(seed), "text": text, "hidden_frames": int(len(hidden)), "hidden_dim": int(hidden.shape[1]) if hidden.ndim == 2 else 0, "eos_frames": [index for index, value in enumerate(capture["eos"]) if value], "eos_count": int(sum(capture["eos"]))})
                    records[-1]["hidden"] = hidden.tolist()
    hook_handle.remove()

    grouped = defaultdict(dict)
    for record in records:
        grouped[(record["voice"], record["context"], record["seed"])][record["target"]] = record
    pairs = []
    for key, pair in grouped.items():
        if set(pair) != {"a", "i"}:
            continue
        left = np.asarray(pair["a"].pop("hidden"), dtype="float32")
        right = np.asarray(pair["i"].pop("hidden"), dtype="float32")
        curve = normalize_curve(left, right)
        pairs.append({"voice": key[0], "context": key[1], "seed": key[2], "a_hidden_frames": len(left), "i_hidden_frames": len(right), "a_eos_count": pair["a"]["eos_count"], "i_eos_count": pair["i"]["eos_count"], "summary": curve_summary(curve)})

    def med(field):
        values = [row["summary"][field] for row in pairs]
        return float(np.median(values)) if values else None

    result = {
        "status": "HIDDEN_TRAJECTORY_DIAGNOSTIC",
        "experiment": "generated_hidden_trajectory",
        "model": {"config_filename": config.name, "model_sha256": model_hash},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__},
        "conditions": conditions,
        "records": records,
        "pairs": pairs,
        "summary": {"generated_records": len(records), "pairs": len(pairs), "median_max_10pct_distance_fraction": med("max_10pct_distance_fraction"), "median_prefix_quarter_fraction": med("prefix_quarter_fraction"), "median_middle_half_fraction": med("middle_half_fraction"), "median_suffix_quarter_fraction": med("suffix_quarter_fraction"), "median_peak_fraction": med("peak_fraction"), "a_eos_count": sum(row["a_eos_count"] for row in pairs), "i_eos_count": sum(row["i_eos_count"] for row in pairs), "elapsed_s": time.time() - started},
        "interpretation": "Hidden-state divergence and EOS differences are architecture diagnostics only. They do not establish acoustic phonetic realization or local decoded preservation.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
