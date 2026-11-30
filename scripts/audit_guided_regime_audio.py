#!/usr/bin/env python3
"""Independent free-recognition audit for the corrected guided-regime battery.

The CTC transcript is never forced to the requested IPA.  This script reports
decoded text, token presence, confidence/entropy and paired duration changes;
it is a diagnostic readout, not a phonetic promotion evaluator.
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
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC


TARGETS = {
    "es_trill": "r", "es_tap": "ɾ", "es_perro_legacy": "r",
    "es_perro_geminate": "r", "es_pero_tap": "ɾ", "cs_r_caron": "r",
    "it_geminate": "r", "it_short": "r", "ood_t_a_t": "a", "ood_a_long": "a",
}


def read_16k(path: Path) -> np.ndarray:
    wave, rate = sf.read(path, dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if rate != 16_000:
        wave = resample_poly(wave, 16_000, rate).astype("float32")
    return np.asarray(wave, dtype="float32")


def greedy_decode(ids: list[int], id_to_token: dict[int, str], blank: int) -> str:
    output = []
    previous = None
    for value in ids:
        value = int(value)
        if value != previous and value != blank:
            token = id_to_token.get(value, "<unk>")
            if token not in {"<pad>", "<s>", "</s>"}:
                output.append(token)
        previous = value
    return "".join(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--wav-root", type=Path, required=True)
    parser.add_argument("--ctc-model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.ctc_model_dir)
    vocab = json.loads((args.ctc_model_dir / "vocab.json").read_text())
    id_to_token = {int(value): key for key, value in vocab.items()}
    blank = int(vocab.get("<pad>", 0))
    model = Wav2Vec2ForCTC.from_pretrained(args.ctc_model_dir).to("cuda").eval()
    manifest = json.loads(args.manifest.read_text())
    records = []
    with torch.inference_mode():
        for item in manifest["records"]:
            path = args.wav_root / item["file"]
            wave = read_16k(path)
            inputs = extractor(wave, sampling_rate=16_000, return_tensors="pt").input_values.to("cuda")
            logits = model(inputs).logits[0].float()
            probs = torch.softmax(logits, dim=-1)
            best = probs.argmax(dim=-1)
            decoded = greedy_decode(best.tolist(), id_to_token, blank)
            token = TARGETS.get(item["case_id"])
            records.append({
                "voice": item["voice"], "case_id": item["case_id"], "mode": item["mode"],
                "seed": item["seed"], "file": item["file"], "requested_target": token,
                "decoded": decoded, "target_present_in_free_decode": bool(token and token in decoded),
                "duration_s": float(item["audio"]["duration_s"]),
                "ctc_frames": int(logits.shape[0]),
                "mean_max_probability": float(probs.max(dim=-1).values.mean().cpu()),
                "mean_frame_entropy": float((-(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)).mean().cpu()),
            })

    grouped = defaultdict(dict)
    for row in records:
        grouped[(row["voice"], row["case_id"], row["seed"])][row["mode"]] = row
    pairs = []
    for key, value in grouped.items():
        if set(value) != {"guided", "unguided"}:
            continue
        guided, unguided = value["guided"], value["unguided"]
        pairs.append({
            "voice": key[0], "case_id": key[1], "seed": key[2],
            "guided_target_present": guided["target_present_in_free_decode"],
            "unguided_target_present": unguided["target_present_in_free_decode"],
            "guided_minus_unguided_duration_s": guided["duration_s"] - unguided["duration_s"],
            "guided_minus_unguided_confidence": guided["mean_max_probability"] - unguided["mean_max_probability"],
            "guided_minus_unguided_entropy": guided["mean_frame_entropy"] - unguided["mean_frame_entropy"],
            "guided_decoded": guided["decoded"], "unguided_decoded": unguided["decoded"],
        })
    result = {
        "status": "DIAGNOSTIC_FREE_RECOGNITION",
        "experiment": "audit_guided_regime_audio",
        "ctc_model_snapshot": args.ctc_model_dir.name,
        "manifest": str(args.manifest), "records": records, "pairs": pairs,
        "summary": {
            "records": len(records), "pairs": len(pairs),
            "guided_free_target_fraction": float(np.mean([r["target_present_in_free_decode"] for r in records if r["mode"] == "guided"])),
            "unguided_free_target_fraction": float(np.mean([r["target_present_in_free_decode"] for r in records if r["mode"] == "unguided"])),
            "guided_minus_unguided_duration_median_s": float(np.median([p["guided_minus_unguided_duration_s"] for p in pairs])),
        },
        "interpretation": "Free greedy CTC decoding uses the checkpoint vocabulary directly and avoids the unavailable phonemizer backend. Target presence does not prove acoustic realization, and absence does not prove capability absence; use calibrated acoustic checks and listening before promotion.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], **result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
