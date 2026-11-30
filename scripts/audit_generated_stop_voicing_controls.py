#!/usr/bin/env python3
"""Measure the validated stop-voicing features on generated specificity controls."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from audit_stop_voicing_endpoint import forced_align, read_24k, stop_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--wav-root", type=Path, required=True)
    parser.add_argument("--ctc-model-dir", type=Path, required=True)
    parser.add_argument("--positive-audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    ctc_dir = args.ctc_model_dir
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(ctc_dir)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(ctc_dir).eval()
    vocab = {token: int(value) for token, value in json.loads((ctc_dir / "vocab.json").read_text()).items()}
    frame_s = float(ctc_model.config.inputs_to_logits_ratio) / 16_000
    manifest = json.loads(args.manifest.read_text())
    records = []
    failures = []
    for item in manifest["records"]:
        try:
            path = args.wav_root / item["file"]
            wave, sample_rate = sf.read(path, dtype="float32")
            if wave.ndim == 2:
                wave = wave.mean(axis=1)
            if sample_rate != 16_000:
                wave = resample_poly(wave, 16_000, sample_rate).astype("float32")
            with torch.no_grad():
                logits = ctc_model(extractor(wave, sampling_rate=16_000, return_tensors="pt").input_values).logits[0].cpu()
            alignment = forced_align(logits, [vocab[item["context"]], vocab[item["target"]], vocab[item["context"]]], vocab["<pad>"], frame_s)
            row = {"voice": item["voice"], "context": item["context"], "target": item["target"], "seed": item["seed"], "file": item["file"], "duration_s": item["audio"]["duration_s"], "alignment": alignment}
            if alignment["status"] == "OK":
                feature = stop_features(read_24k(path), alignment["spans"][1]["start_s"], alignment["spans"][1]["end_s"])
                row["target_feature"] = feature.tolist() if feature is not None else None
            records.append(row)
        except Exception as exc:
            failures.append({"file": item.get("file"), "error": f"{type(exc).__name__}: {exc}"})

    grouped = defaultdict(list)
    for row in records:
        if row.get("target_feature") is not None:
            grouped[row["target"]].append(row)
    summary = {}
    for target, rows in sorted(grouped.items()):
        values = np.asarray([row["target_feature"] for row in rows], dtype="float32")
        frames = [row["alignment"]["spans"][1]["frames"] for row in rows]
        summary[target] = {
            "records": len(rows),
            "median_log_energy": float(np.median(values[:, 0])),
            "median_periodicity": float(np.median(values[:, 1])),
            "median_low_frequency_ratio": float(np.median(values[:, 2])),
            "median_target_frames": float(statistics.median(frames)),
            "one_frame_fraction": float(np.mean(np.asarray(frames) <= 1)),
        }

    positive = json.loads(args.positive_audit.read_text())
    positive_rows = positive["generated_records"]
    positive_summary = {}
    for target in ("t", "d"):
        values = np.asarray([row["target_feature"] for row in positive_rows if row.get("target") == target], dtype="float32")
        positive_summary[target] = {"records": len(values), "median_log_energy": float(np.median(values[:, 0]))}
    result = {
        "status": "DIAGNOSTIC_SPECIFICITY_CONTROL",
        "experiment": "generated_stop_voicing_specificity_controls",
        "ctc_model_snapshot": ctc_dir.name,
        "ctc_frame_s": frame_s,
        "source_manifest": str(args.manifest),
        "positive_reference": str(args.positive_audit),
        "records": records,
        "failures": failures,
        "summary": summary,
        "positive_reference_summary": positive_summary,
        "interpretation": "These are transcript-located acoustic specificity controls. Non-stop targets can be energetic or voiced and are not expected to be clean negative classes; EOS failures and one-frame spans remain explicit and no phonetic promotion follows.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "records": len(records), "failures": len(failures), "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
