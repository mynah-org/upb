#!/usr/bin/env python3
"""Record per-head causal text attention on guided Pocket generations.

The production attention output is unchanged.  The wrapper computes an
instrumentation-only probability copy and stores per-layer/head summaries,
avoiding the all-head averaging used by the historical C24 artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
import torch


CASES = [
    {"id": "es_trill", "text": "ˈpero", "target": "r"},
    {"id": "es_tap", "text": "ˈpeɾo", "target": "ɾ"},
    {"id": "es_relabel", "text": "pˈerːo", "target": "rː"},
    {"id": "it_geminate", "text": "aˈrːa", "target": "rː"},
    {"id": "ood_spaced", "text": "t a t", "target": "a"},
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def attention_weights(query: torch.Tensor, key: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * (query.shape[-1] ** -0.5)
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, float("-inf"))
        else:
            scores = scores + mask.to(scores.dtype)
    return torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)


def token_span(tokenizer, text: str, target: str) -> tuple[int, int, int]:
    # SentencePiece's standalone encoding includes a word-prefix token and can
    # differ from the tokenization of the same substring in context.  Use the
    # contextual character offsets instead; a token overlapping the target is
    # the smallest defensible text-attention unit for a fused piece.
    backend = getattr(tokenizer, "tokenizer", tokenizer)
    encoding = backend.encode(text)
    starts = [i for i in range(len(text)) if text.startswith(target, i)]
    if len(starts) != 1:
        raise RuntimeError(f"target character span is ambiguous: text={text!r} target={target!r}")
    char_start = starts[0]
    char_end = char_start + len(target)
    token_indices = [
        i for i, (left, right) in enumerate(encoding.offsets)
        if right > char_start and left < char_end
    ]
    if not token_indices:
        raise RuntimeError(
            f"target has no contextual token span: text={text!r} target={target!r} "
            f"tokens={encoding.tokens} offsets={encoding.offsets}"
        )
    return len(encoding.ids), min(token_indices), max(token_indices) + 1


def summarize(events: list[dict], layers: int, text_len: int, target_start: int, target_end: int) -> tuple[dict, list[dict]]:
    usable = len(events) - (len(events) % layers)
    if usable == 0:
        raise RuntimeError("no flow attention events captured")
    events = events[:usable]
    first = events[0]
    prefix_len = int(first["key_len"] - 1 - text_len)
    if prefix_len < 0:
        raise RuntimeError(f"invalid prefix length: {first['key_len']=} {text_len=}")
    frames = usable // layers
    # Right-aligned prefixes and generated-history growth make key_len vary by
    # frame.  Project each event to fixed text spans before stacking; padding
    # the raw attention matrices would silently mix history with text.
    target_rows, text_rows, left_rows, right_rows = [], [], [], []
    for event in events:
        weights = np.asarray(event["weights"], dtype="float64")
        event_prefix = int(event["key_len"] - 1 - text_len)
        if event_prefix < 0 or event_prefix + text_len > weights.shape[-1]:
            raise RuntimeError(f"invalid event prefix: {event['key_len']=} {text_len=} {weights.shape=}")
        text_slice = weights[:, event_prefix : event_prefix + text_len]
        target_rows.append(text_slice[:, target_start:target_end].sum(axis=-1))
        text_rows.append(text_slice.sum(axis=-1))
        left_rows.append(text_slice[:, :target_start].sum(axis=-1))
        right_rows.append(text_slice[:, target_end:].sum(axis=-1))
    target = np.stack(target_rows).reshape(frames, layers, first["heads"])
    text = np.stack(text_rows).reshape(frames, layers, first["heads"])
    left = np.stack(left_rows).reshape(frames, layers, first["heads"])
    right = np.stack(right_rows).reshape(frames, layers, first["heads"])
    rows: list[dict] = []
    for layer in range(layers):
        for head in range(first["heads"]):
            curve = target[:, layer, head]
            text_curve = text[:, layer, head]
            peak = int(np.argmax(curve))
            rows.append(
                {
                    "layer": layer,
                    "head": head,
                    "target_mean": float(curve.mean()),
                    "target_peak": float(curve.max()),
                    "target_peak_frame": peak,
                    "target_peak_fraction": float(peak / max(frames, 1)),
                    "target_text_normalized_mean": float(np.divide(curve, text_curve + 1e-12).mean()),
                    "left_mean": float(left[:, layer, head].mean()),
                    "right_mean": float(right[:, layer, head].mean()),
                    "monotonic_order_score": float(
                        (right[:, layer, head].argmax() - left[:, layer, head].argmax()) / max(frames, 1)
                    ),
                }
            )
    rows.sort(key=lambda row: (row["target_text_normalized_mean"], row["target_mean"]), reverse=True)
    aggregate = {
        "frames": frames,
        "layers": layers,
        "heads": int(first["heads"]),
        "prefix_len": prefix_len,
        "target_span": [target_start, target_end],
        "all_head_target_mean": float(target.mean()),
        "all_head_target_peak_fraction": float(np.argmax(target.mean(axis=(1, 2))) / max(frames, 1)),
        "top_heads": rows[:16],
    }
    return aggregate, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--pocket-root", type=Path, required=True)
    parser.add_argument("--phoneme-root", type=Path, required=True)
    parser.add_argument("--n-bins", type=int, default=4006)
    parser.add_argument("--voice", type=Path, action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", default=None)
    args = parser.parse_args()
    args.seed = args.seed or [11, 29]

    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes.batch import PhonemeBatchTTS

    tts = PhonemeBatchTTS.load(
        args.model_dir,
        device="cuda",
        tokenizer=str(args.model_dir / "tokenizer.json"),
        n_bins=args.n_bins,
        temp=0.3,
        cfg=2.0,
        eos_threshold=-1.0,
        eos_countdown=1,
        n_steps=1,
        max_frames=375,
        voice_sec=5.0,
    )
    tokenizer = tts.flow.conditioner.tokenizer
    layer_count = len(tts.flow.transformer.layers)
    expected_heads = int(getattr(tts.flow.transformer, "num_heads", 16))
    local = threading.local()
    events: list[dict] = []
    import torch.nn.functional as functional

    original = functional.scaled_dot_product_attention

    def wrapped(query, key, value, attn_mask=None, dropout_p=0.0, **kwargs):
        output = original(query, key, value, attn_mask, dropout_p, **kwargs)
        if getattr(local, "enabled", False) and query.shape[-2] == 1 and query.shape[1] == expected_heads:
            with torch.inference_mode():
                probs = attention_weights(query, key, attn_mask)
                events.append({"key_len": int(probs.shape[-1]), "heads": int(probs.shape[1]), "weights": probs[0, :, 0, :].float().cpu().numpy().tolist()})
        return output

    functional.scaled_dot_product_attention = wrapped
    records: list[dict] = []
    try:
        for voice_label, raw_voice in args.voice:
            voice_path = Path(raw_voice).absolute()
            voice = tts.voice_latents(str(voice_path))
            for case in CASES:
                text_len, target_start, target_end = token_span(tokenizer, case["text"], case["target"])
                for seed in args.seed:
                    events.clear()
                    torch.manual_seed(int(seed))
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(int(seed))
                    local.enabled = True
                    try:
                        tts.generate([(case["text"], voice)], seed=int(seed))
                    finally:
                        local.enabled = False
                    aggregate, heads = summarize(events, layer_count, text_len, target_start, target_end)
                    records.append({"voice": voice_label, "voice_path": str(voice_path), "case_id": case["id"], "text": case["text"], "target": case["target"], "seed": int(seed), "attention": aggregate, "per_head": heads})
    finally:
        functional.scaled_dot_product_attention = original

    result = {
        "status": "COMPLETE",
        "experiment": "guided_per_head_attention",
        "model_sha256": sha256(args.model_dir / "model.safetensors"),
        "tokenizer_sha256": sha256(args.model_dir / "tokenizer.json"),
        "guided": {"cfg": 2.0, "temperature": 0.3, "eos_threshold": -1.0, "eos_countdown": 1, "voice_sec": 5.0},
        "layers": layer_count,
        "heads": expected_heads,
        "records": records,
        "interpretation": "Per-head attention is an alignment candidate only; causal authority requires held-out boundaries and intervention.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps({"status": result["status"], "records": len(records), "layers": layer_count, "heads": expected_heads}, indent=2))


if __name__ == "__main__":
    main()
