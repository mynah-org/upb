#!/usr/bin/env python3
"""Audit generated quantity pairs with an independent CTC posterior and waveform features.

The CTC model is optional and supplied by ``--ctc-model-dir``.  The audit never
uses the generator's hidden states or planned phone boundaries.  A forced span
of one CTC frame is explicitly treated as an invalid localizer for promotion,
even when its score is numerically high.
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


def frame_waveform(path: Path, start_s: float | None = None, end_s: float | None = None) -> dict:
    wave, sample_rate = sf.read(path, dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    wave = np.asarray(wave, dtype=np.float64)
    if start_s is not None and end_s is not None:
        lo = max(0, int(start_s * sample_rate))
        hi = min(len(wave), max(lo + 1, int(end_s * sample_rate)))
        wave = wave[lo:hi]
    if len(wave) == 0:
        return {"samples": 0, "rms": None, "spectral_centroid_hz": None}
    window = np.hanning(len(wave))
    spec = np.abs(np.fft.rfft(wave * window)) ** 2
    freqs = np.fft.rfftfreq(len(wave), 1 / sample_rate)
    return {
        "samples": int(len(wave)),
        "rms": float(np.sqrt(np.mean(wave * wave) + 1e-12)),
        "spectral_centroid_hz": float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12)),
    }


def forced_align(logits: torch.Tensor, token_ids: list[int], blank: int, frame_s: float) -> dict:
    logp = torch.log_softmax(logits, dim=-1)
    extended = [blank]
    for token_id in token_ids:
        extended.extend([token_id, blank])
    time_steps, _ = logp.shape
    states = len(extended)
    neg = -1e9
    dp = torch.full((time_steps, states), neg)
    back = torch.full((time_steps, states), -1, dtype=torch.long)
    dp[0, 0] = logp[0, extended[0]]
    dp[0, 1] = logp[0, extended[1]]
    for t in range(1, time_steps):
        for state in range(states):
            candidates = [(dp[t - 1, state], state)]
            if state:
                candidates.append((dp[t - 1, state - 1], state - 1))
            if state > 1 and extended[state] != blank and extended[state] != extended[state - 2]:
                candidates.append((dp[t - 1, state - 2], state - 2))
            value, previous = max(candidates, key=lambda item: float(item[0]))
            dp[t, state] = value + logp[t, extended[state]]
            back[t, state] = previous
    end = max((states - 1, states - 2), key=lambda state: float(dp[-1, state]))
    path = []
    state = end
    for t in range(time_steps - 1, -1, -1):
        path.append(state)
        state = int(back[t, state]) if t else 0
    path.reverse()
    spans = []
    for index, token_id in enumerate(token_ids):
        occupied = [t for t, value in enumerate(path) if value == 2 * index + 1]
        if not occupied:
            return {"status": "INVALID", "reason": "missing_phone", "score": float(dp[-1, end] / time_steps)}
        spans.append({"start_s": min(occupied) * frame_s, "end_s": (max(occupied) + 1) * frame_s, "frames": len(occupied)})
    return {"status": "OK", "score": float(dp[-1, end] / time_steps), "spans": spans}


def paired_summary(records: list[dict]) -> dict:
    grouped = defaultdict(dict)
    for record in records:
        key = (record["voice"], record["context"], record["seed"])
        grouped[key][record["quantity"]] = record
    pairs = [value for value in grouped.values() if set(value) == {"short", "long"}]
    def delta(field: str) -> list[float]:
        return [float(pair["long"][field]) - float(pair["short"][field]) for pair in pairs]
    duration = delta("duration_s")
    ctc_margin = delta("ctc_logprob_margin")
    target_frames = [pair["long"]["alignment"]["spans"][1]["frames"] for pair in pairs if pair["long"]["alignment"].get("status") == "OK"]
    target_frames += [pair["short"]["alignment"]["spans"][1]["frames"] for pair in pairs if pair["short"]["alignment"].get("status") == "OK"]
    return {
        "pairs": len(pairs),
        "duration_long_minus_short_s": {"median": float(np.median(duration)), "mean": float(np.mean(duration)), "positive_fraction": float(np.mean(np.asarray(duration) > 0))},
        "ctc_logprob_margin_long_minus_short": {"median": float(np.median(ctc_margin)), "mean": float(np.mean(ctc_margin)), "positive_fraction": float(np.mean(np.asarray(ctc_margin) > 0))},
        "forced_target_frames": {"n": len(target_frames), "median": float(np.median(target_frames)) if target_frames else None, "one_frame_fraction": float(np.mean(np.asarray(target_frames) <= 1)) if target_frames else None},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--wav-root", type=Path, required=True)
    parser.add_argument("--ctc-model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    ctc_dir = args.ctc_model_dir
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(ctc_dir)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(ctc_dir).eval()
    vocab = json.loads((ctc_dir / "vocab.json").read_text())
    token_to_id = {token: int(value) for token, value in vocab.items()}
    id_to_token = {value: token for token, value in token_to_id.items()}
    blank = token_to_id["<pad>"]
    frame_s = float(ctc_model.config.inputs_to_logits_ratio) / 16_000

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
            logits = ctc_model(feature_extractor(wave, sampling_rate=16_000, return_tensors="pt").input_values).logits[0].cpu()
        context = item["context"]
        target = item["ipa"].split()[1]
        alignment = forced_align(logits, [token_to_id[context], token_to_id[target], token_to_id[context]], blank, frame_s)
        posterior = torch.softmax(logits, dim=-1).numpy()
        decoded = []
        for token_id in logits.argmax(dim=-1).tolist():
            token = id_to_token[token_id]
            if token == "<pad>" or (decoded and token == decoded[-1]):
                continue
            decoded.append(token)
        item_result = {
            "voice": item["voice"], "context": context, "quantity": item["quantity"], "seed": item["seed"],
            "duration_s": item["audio"]["duration_s"],
            "ctc_logprob_a": float(np.log(posterior[:, token_to_id["a"]] + 1e-12).mean()),
            "ctc_logprob_aː": float(np.log(posterior[:, token_to_id["aː"]] + 1e-12).mean()),
            "ctc_logprob_margin": float(np.log(posterior[:, token_to_id["aː"]] + 1e-12).mean() - np.log(posterior[:, token_to_id["a"]] + 1e-12).mean()),
            "decoded": decoded,
            "alignment": alignment,
            "waveform": frame_waveform(path),
        }
        records.append(item_result)

    valid_spans = [r["alignment"]["spans"][1]["frames"] for r in records if r["alignment"].get("status") == "OK"]
    result = {
        "status": "DIAGNOSTIC_NEGATIVE",
        "experiment": "generated_quantity_endpoint_audit",
        "source_manifest": manifest.get("model", {}),
        "ctc_model": str(ctc_dir.name),
        "ctc_frame_s": frame_s,
        "records": records,
        "summary": paired_summary(records),
        "localizer_gate": {
            "status": "FAIL" if valid_spans and float(np.mean(np.asarray(valid_spans) <= 1)) > 0.5 else "PASS",
            "valid_alignments": len(valid_spans),
            "one_frame_fraction": float(np.mean(np.asarray(valid_spans) <= 1)) if valid_spans else None,
            "reason": "A one-frame forced target span cannot support local acoustic preservation or quantity measurement." if valid_spans and float(np.mean(np.asarray(valid_spans) <= 1)) > 0.5 else None,
        },
        "interpretation": "Independent CTC posteriors and forced spans are diagnostic only. The localizer gate must pass before any target-window acoustic effect can count as phonetic realization.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "pairs": result["summary"]["pairs"], "localizer_gate": result["localizer_gate"], "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
