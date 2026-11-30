#!/usr/bin/env python3
"""Independent direct-vocabulary CTC readout for B26 paired audio."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC


def read(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim == 2: x = x.mean(axis=1)
    if sr != 16000: x = resample_poly(x, 16000, sr).astype("float32")
    return x


def decode(ids, vocab, blank):
    out, prev = [], None
    for value in ids:
        value = int(value)
        if value != prev and value != blank:
            token = vocab.get(value, "<unk>")
            if token not in {"<pad>", "<s>", "</s>"}: out.append(token)
        prev = value
    return "".join(out)


def resolve_latest(path: Path) -> Path:
    if path.exists(): return path
    if path.name.endswith("-LATEST"):
        candidates = sorted(path.parent.glob(path.name[:-7] + "-*"))
    elif path.parent.name.endswith("-LATEST"):
        prefix = path.parent.name[:-7]
        candidates = sorted(path.parent.parent.glob(prefix + "-*/" + path.name))
    else:
        candidates = []
    if not candidates: raise FileNotFoundError(path)
    return candidates[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--wav-root", type=Path, required=True)
    ap.add_argument("--ctc-model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--experiment-id", default="B27-interface-ctc-free-recognition")
    args = ap.parse_args()
    args.manifest = resolve_latest(args.manifest)
    args.wav_root = resolve_latest(args.wav_root)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.ctc_model_dir)
    vocab = json.loads((args.ctc_model_dir / "vocab.json").read_text())
    id_to_token = {int(v): k for k, v in vocab.items()}
    blank = int(vocab.get("<pad>", 0))
    model = Wav2Vec2ForCTC.from_pretrained(args.ctc_model_dir).to("cuda").eval()
    manifest = json.loads(args.manifest.read_text())
    rows = []
    with torch.inference_mode():
        for item in manifest["records"]:
            ipa = item["text"]
            target = "r" if "r" in ipa else "ɾ" if "ɾ" in ipa else next((c for c in "aeiou" if c in ipa), None)
            wave = read(args.wav_root / item["file"])
            inp = extractor(wave, sampling_rate=16000, return_tensors="pt").input_values.to("cuda")
            logits = model(inp).logits[0].float()
            probs = logits.softmax(-1)
            decoded = decode(logits.argmax(-1).tolist(), id_to_token, blank)
            rows.append({"arm": item["arm"], "voice": item["voice"], "row": item["row"],
                         "target": target, "decoded": decoded,
                         "target_present": bool(target and target in decoded),
                         "duration_s": item["duration_s"],
                         "mean_max_probability": float(probs.max(-1).values.mean().cpu()),
                         "mean_entropy": float((-(probs * probs.clamp_min(1e-12).log()).sum(-1)).mean().cpu())})
    grouped = defaultdict(dict)
    for row in rows: grouped[(row["voice"], row["row"])][row["arm"]] = row
    pairs = []
    for key, group in grouped.items():
        if not all(arm in group for arm in ("baseline", "atomic", "factorized")): continue
        b = group["baseline"]
        pairs.append({"voice": key[0], "row": key[1], "target": b["target"],
                      "baseline_target_present": b["target_present"],
                      "atomic_target_present": group["atomic"]["target_present"],
                      "factorized_target_present": group["factorized"]["target_present"],
                      "atomic_minus_baseline_duration_s": group["atomic"]["duration_s"] - b["duration_s"],
                      "factorized_minus_baseline_duration_s": group["factorized"]["duration_s"] - b["duration_s"]})
    result = {"status": "DIAGNOSTIC_FREE_RECOGNITION", "experiment": args.experiment_id,
              "manifest": str(args.manifest), "ctc_model": args.ctc_model_dir.name, "rows": rows, "pairs": pairs,
              "interpretation": "Direct CTC vocabulary readout only. It is not a calibrated local phonetic evaluator and cannot promote the interface without acoustic preservation and listening evidence."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps({"status": result["status"], "rows": len(rows), "pairs": len(pairs)}, indent=2))


if __name__ == "__main__": main()
