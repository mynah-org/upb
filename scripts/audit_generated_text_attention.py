#!/usr/bin/env python3
"""Audit generated-frame attention to text tokens in Pocket's streaming KV cache.

This is an architecture diagnostic.  The wrapped scaled-dot-product attention
returns the original output unchanged; it only computes a CPU-side copy of the
attention probabilities for the FlowLM generation thread.  Attention to a
requested token is not evidence of local acoustic realization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import threading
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


def attention_weights(query: torch.Tensor, key: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Recompute probabilities without changing the production attention call."""
    scale = query.shape[-1] ** -0.5
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    if mask is not None:
        allowed = mask.to(torch.bool)
        scores = scores.masked_fill(~allowed, float("-inf"))
    return torch.softmax(scores, dim=-1)


def span_lengths(tokenizer, context: str, target: str) -> tuple[int, int, int]:
    full = tokenizer.encode(f"{context} {target} {context}")
    target_ids = tokenizer.encode(target)
    matches = [
        index
        for index in range(len(full) - len(target_ids) + 1)
        if full[index : index + len(target_ids)] == target_ids
    ]
    if len(matches) != 1:
        # SentencePiece may attach a preceding-space marker to the target.  In
        # that case the target still occupies the token immediately before the
        # second context span; the exact span is recorded from the full prompt.
        left = tokenizer.encode(context)
        right = tokenizer.encode(context)
        candidate = len(full) - len(right) - len(target_ids)
        matches = [candidate] if candidate >= len(left) else []
    if len(matches) != 1:
        raise RuntimeError(f"cannot infer target token span: full={full}, target={target_ids}")
    target_start = matches[0]
    target_end = target_start + len(target_ids)
    if not (0 <= target_start < target_end <= len(full)):
        raise RuntimeError(
            f"cannot infer target token span: full={full}, left={left}, through_target={through_target}"
        )
    return len(full), target_start, target_end


def summarize_curve(values: list[float]) -> dict:
    array = np.asarray(values, dtype="float64")
    if not len(array):
        return {"frames": 0}
    total = float(array.sum())
    peak = int(np.argmax(array))
    return {
        "frames": int(len(array)),
        "mean": float(array.mean()),
        "max": float(array.max()),
        "integral_fraction": float(total / max(len(array), 1)),
        "peak_frame": peak,
        "peak_fraction": float(peak / max(len(array), 1)),
        "first_quarter_fraction": float(array[: max(1, len(array) // 4)].sum() / max(total, 1e-12)),
        "last_quarter_fraction": float(array[3 * len(array) // 4 :].sum() / max(total, 1e-12)),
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

    voices = {label: Path(path).expanduser().absolute() for label, path in args.voice}
    conditions = json.loads(args.manifest.read_text())["conditions"]
    local = threading.local()
    capture = {"events": []}

    import torch.nn.functional as functional

    original_attention = functional.scaled_dot_product_attention

    def wrapped_attention(query, key, value, attn_mask=None, dropout_p=0.0, **kwargs):
        output = original_attention(query, key, value, attn_mask, dropout_p, **kwargs)
        if getattr(local, "enabled", False) and query.shape[-2] == 1:
            with torch.inference_mode():
                probabilities = attention_weights(query, key, attn_mask)
                # Mean over query heads and the single query position.  Keep
                # the key axis so token and generated-history spans are auditable.
                mean_weights = probabilities.mean(dim=(0, 1, 2)).cpu().numpy().astype("float32")
            capture["events"].append(mean_weights.tolist())
        return output

    functional.scaled_dot_product_attention = wrapped_attention
    original_run = model._run_flow_lm

    def wrapped_run(self, model_state, text_tokens=None, backbone_input_latents=None, audio_conditioning=None):
        generation_frame = backbone_input_latents is not None and backbone_input_latents.shape[1] > 0
        previous = getattr(local, "enabled", False)
        if generation_frame:
            local.enabled = True
        try:
            return original_run(model_state, text_tokens, backbone_input_latents, audio_conditioning)
        finally:
            local.enabled = previous

    model._run_flow_lm = types.MethodType(wrapped_run, model)
    started = time.time()
    records = []
    for voice_label, voice_path in voices.items():
        state = model.get_state_for_audio_prompt(str(voice_path), truncate=True)
        for context in conditions["contexts"]:
            for target in conditions["targets"]:
                for seed in conditions["seeds"]:
                    text = f"{context} {target} {context}"
                    text_len, target_start, target_end = span_lengths(
                        model.flow_lm.conditioner.tokenizer, context, target
                    )
                    capture["events"] = []
                    torch.manual_seed(int(seed))
                    model.generate_audio(
                        state,
                        text,
                        max_tokens=conditions["max_tokens"],
                        frames_after_eos=conditions["frames_after_eos"],
                        copy_state=True,
                    )
                    events = capture["events"]
                    if not events:
                        raise RuntimeError("no streaming attention events captured")
                    first_key_len = len(events[0])
                    prefix_len = first_key_len - 1 - text_len
                    if prefix_len < 0:
                        raise RuntimeError(
                            f"invalid KV prefix: key_len={first_key_len}, text_len={text_len}"
                        )
                    target_mass, left_mass, right_mass, text_mass, history_mass = [], [], [], [], []
                    layer_count = len(model.flow_lm.transformer.layers)
                    if len(events) % layer_count:
                        raise RuntimeError(
                            f"attention event count {len(events)} is not divisible by layer count {layer_count}"
                        )
                    for frame_index in range(0, len(events), layer_count):
                        array = np.mean(
                            np.asarray(events[frame_index : frame_index + layer_count], dtype="float64"),
                            axis=0,
                        )
                        text_slice = array[prefix_len : prefix_len + text_len]
                        target_mass.append(float(array[prefix_len + target_start : prefix_len + target_end].sum()))
                        left_mass.append(float(text_slice[:target_start].sum()))
                        right_mass.append(float(text_slice[target_end:].sum()))
                        text_mass.append(float(text_slice.sum()))
                        history_mass.append(float(array[prefix_len + text_len :].sum()))
                    records.append(
                        {
                            "voice": voice_label,
                            "context": context,
                            "target": target,
                            "seed": int(seed),
                            "text": text,
                            "text_token_count": text_len,
                            "target_token_span": [target_start, target_end],
                            "kv_prefix_len": prefix_len,
                            "attention_layers": len(model.flow_lm.transformer.layers),
                            "attention_calls": len(events),
                            "generation_frames": len(target_mass),
                            "target_mass": target_mass,
                            "left_context_mass": left_mass,
                            "right_context_mass": right_mass,
                            "text_mass": text_mass,
                            "generated_history_mass": history_mass,
                            "target_summary": summarize_curve(target_mass),
                            "text_summary": summarize_curve(text_mass),
                        }
                    )

    functional.scaled_dot_product_attention = original_attention
    grouped = defaultdict(dict)
    for record in records:
        grouped[(record["voice"], record["context"], record["seed"])][record["target"]] = record
    pairs = []
    for key, pair in grouped.items():
        if set(pair) != {"a", "i"}:
            continue
        a = pair["a"]
        i = pair["i"]
        a_curve = np.asarray(a["target_mass"], dtype="float64")
        i_curve = np.asarray(i["target_mass"], dtype="float64")
        pairs.append(
            {
                "voice": key[0],
                "context": key[1],
                "seed": key[2],
                "a_target": a["target_summary"],
                "i_target": i["target_summary"],
                "a_text_mean": float(np.mean(a["text_mass"])),
                "i_text_mean": float(np.mean(i["text_mass"])),
                "a_history_mean": float(np.mean(a["generated_history_mass"])),
                "i_history_mean": float(np.mean(i["generated_history_mass"])),
                "target_mass_difference_mean": float(np.mean(i_curve) - np.mean(a_curve)),
            }
        )

    def median(path):
        values = []
        for row in pairs:
            value = row
            for part in path.split("."):
                value = value[part]
            values.append(value)
        return float(np.median(values)) if values else None

    result = {
        "status": "TEXT_ATTENTION_DIAGNOSTIC",
        "experiment": "generated_text_attention",
        "hypothesis": "Generated frames may allocate concentrated causal attention to the requested text token if the internal state is locally aligned.",
        "interpretation_contract": "Attention allocation is an architecture diagnostic only; decoded local acoustic realization, neighboring preservation, and independent controls remain necessary.",
        "model": {"config_filename": config.name, "model_sha256": model_hash},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__},
        "conditions": conditions,
        "records": records,
        "pairs": pairs,
        "summary": {
            "generated_records": len(records),
            "pairs": len(pairs),
            "median_a_target_mean": median("a_target.mean"),
            "median_i_target_mean": median("i_target.mean"),
            "median_target_mass_difference_i_minus_a": median("target_mass_difference_mean"),
            "median_a_target_peak_fraction": median("a_target.peak_fraction"),
            "median_i_target_peak_fraction": median("i_target.peak_fraction"),
            "elapsed_s": time.time() - started,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
