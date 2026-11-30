#!/usr/bin/env python3
"""Independent direct-vocabulary CTC diagnostic for relabeling audio."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC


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
    ap.add_argument("--experiment-id", default="A27-cross-language-relabel-ctc-diagnostic")
    args = ap.parse_args()
    args.manifest = resolve_latest(args.manifest)
    args.wav_root = resolve_latest(args.wav_root)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.ctc_model_dir)
    vocab = json.loads((args.ctc_model_dir / "vocab.json").read_text())
    id_to_token = {int(v): k for k, v in vocab.items()}
    blank = int(vocab.get("<pad>", 0))
    model = Wav2Vec2ForCTC.from_pretrained(args.ctc_model_dir).to("cuda").eval()
    rows = []
    with torch.inference_mode():
        for item in json.loads(args.manifest.read_text())["records"]:
            wave, sr = sf.read(str(args.wav_root / item["file"]), dtype="float32")
            if wave.ndim == 2: wave = wave.mean(axis=1)
            if sr != 16000: wave = resample_poly(wave, 16000, sr).astype("float32")
            logits = model(extractor(wave, sampling_rate=16000, return_tensors="pt").input_values.to("cuda")).logits[0].float()
            probs = logits.softmax(-1)
            out, prev = [], None
            for value in logits.argmax(-1).tolist():
                value = int(value)
                if value != prev and value != blank:
                    token = id_to_token.get(value, "<unk>")
                    if token not in {"<pad>", "<s>", "</s>"}: out.append(token)
                prev = value
            decoded = "".join(out)
            requested = item["requested_property"]
            target = "ɾ" if requested == "tap" else "r"
            rows.append({**item, "decoded": decoded, "target": target,
                         "target_present": target in decoded,
                         "mean_max_probability": float(probs.max(-1).values.mean().cpu()),
                         "mean_entropy": float((-(probs * probs.clamp_min(1e-12).log()).sum(-1)).mean().cpu())})
    result = {"status": "DIAGNOSTIC_FREE_RECOGNITION", "experiment": args.experiment_id,
              "manifest": str(args.manifest), "ctc_model": args.ctc_model_dir.name,
              "rows": rows,
              "interpretation": "Direct CTC readout is an independent transcript-presence diagnostic only; it cannot distinguish trill from tap reliably or promote relabeling without calibrated acoustic measures and listening."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps({"status": result["status"], "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
