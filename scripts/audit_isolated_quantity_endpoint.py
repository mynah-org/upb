#!/usr/bin/env python3
"""Audit the isolated quantity ceiling with an independent CTC posterior.

Isolation removes the contextual phone-localization problem, so this is a
useful ceiling/control test.  It is deliberately not a promotion test: there
is no surrounding acoustic content to preserve, and output duration remains
entangled with EOS and prosody.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly


def one_token_span_frames(logits: torch.Tensor, token_id: int, blank: int) -> int | None:
    """Return CTC Viterbi occupancy for one requested token, if present."""
    logp = torch.log_softmax(logits, dim=-1)
    extended = [blank, token_id, blank]
    time_steps = logp.shape[0]
    dp = torch.full((time_steps, 3), -1e9)
    back = torch.full((time_steps, 3), -1, dtype=torch.long)
    dp[0, 0] = logp[0, blank]
    dp[0, 1] = logp[0, token_id]
    for t in range(1, time_steps):
        for state in range(3):
            choices = [(dp[t - 1, state], state)]
            if state:
                choices.append((dp[t - 1, state - 1], state - 1))
            value, previous = max(choices, key=lambda item: float(item[0]))
            dp[t, state] = value + logp[t, extended[state]]
            back[t, state] = previous
    state = max((1, 2), key=lambda value: float(dp[-1, value]))
    path = []
    for t in range(time_steps - 1, -1, -1):
        path.append(state)
        state = int(back[t, state]) if t else 0
    return sum(value == 1 for value in reversed(path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--wav-root", type=Path, required=True)
    parser.add_argument("--ctc-model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    ctc_dir = args.ctc_model_dir
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(ctc_dir)
    model = Wav2Vec2ForCTC.from_pretrained(ctc_dir).eval()
    vocab = json.loads((ctc_dir / "vocab.json").read_text())
    token_to_id = {token: int(value) for token, value in vocab.items()}
    id_to_token = {value: token for token, value in token_to_id.items()}
    blank = token_to_id["<pad>"]

    manifest = json.loads(args.manifest.read_text())
    records = []
    for item in manifest["records"]:
        path = args.wav_root / item["file"]
        wave, sample_rate = sf.read(path, dtype="float32")
        if wave.ndim == 2:
            wave = wave.mean(axis=1)
        if sample_rate != 16_000:
            wave = resample_poly(wave, 16_000, sample_rate).astype("float32")
        with torch.no_grad():
            logits = model(extractor(wave, sampling_rate=16_000, return_tensors="pt").input_values).logits[0]
        posterior = torch.softmax(logits, dim=-1).cpu().numpy()
        decoded = []
        for token_id in logits.argmax(dim=-1).tolist():
            token = id_to_token[token_id]
            if token == "<pad>" or (decoded and token == decoded[-1]):
                continue
            decoded.append(token)
        log_a = float(np.log(posterior[:, token_to_id["a"]] + 1e-12).mean())
        log_a_long = float(np.log(posterior[:, token_to_id["aː"]] + 1e-12).mean())
        records.append({
            "voice": item["voice"], "quantity": item["quantity"], "seed": item["seed"],
            "duration_s": item["audio"]["duration_s"],
            "ctc_logprob_a": log_a, "ctc_logprob_aː": log_a_long,
            "ctc_margin_aː_minus_a": log_a_long - log_a, "decoded": decoded,
            "ctc_forced_target_frames": one_token_span_frames(logits, token_to_id[item["ipa"]], blank),
        })

    pairs = defaultdict(dict)
    for record in records:
        pairs[(record["voice"], record["seed"])][record["quantity"]] = record
    complete = [pair for pair in pairs.values() if set(pair) == {"short", "long"}]
    duration_delta = np.asarray([p["long"]["duration_s"] - p["short"]["duration_s"] for p in complete], dtype=float)
    margin_delta = np.asarray([p["long"]["ctc_margin_aː_minus_a"] - p["short"]["ctc_margin_aː_minus_a"] for p in complete], dtype=float)
    span_delta = np.asarray([p["long"]["ctc_forced_target_frames"] - p["short"]["ctc_forced_target_frames"] for p in complete], dtype=float)
    result = {
        "status": "DIAGNOSTIC_CEILING_ONLY",
        "experiment": "isolated_quantity_ceiling",
        "source_manifest": manifest.get("model_sha256"),
        "ctc_model_snapshot": ctc_dir.name,
        "records": records,
        "summary": {
            "pairs": len(complete),
            "duration_long_minus_short_s": {"median": float(np.median(duration_delta)), "mean": float(np.mean(duration_delta)), "positive_fraction": float(np.mean(duration_delta > 0))},
            "ctc_margin_long_minus_short": {"median": float(np.median(margin_delta)), "mean": float(np.mean(margin_delta)), "positive_fraction": float(np.mean(margin_delta > 0))},
            "ctc_forced_target_frames_long_minus_short": {"median": float(np.median(span_delta)), "mean": float(np.mean(span_delta)), "positive_fraction": float(np.mean(span_delta > 0))},
        },
        "limitations": [
            "isolated output has no neighboring-content preservation test",
            "whole-output duration is confounded by EOS and prosody",
            "CTC posterior is not an independently calibrated acoustic duration measure",
        ],
        "interpretation": "A positive isolated CTC margin would justify improving local acoustic localization, but cannot establish quantity realization or UPB success by itself.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
