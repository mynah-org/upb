#!/usr/bin/env python3
"""Calibrate CTC quantity margins on independently annotated natural speech.

The annotated phone spans are used only to calibrate the evaluator.  This
script does not evaluate generated files and therefore cannot promote a model
or a capability.  It reports pooled and speaker-disjoint AUC for the same
``a`` versus ``aː`` posterior margin used by the generated endpoint audits.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score


def sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_audio(reference: str, dataset_root: Path) -> Path:
    path = Path(reference)
    if path.is_file():
        return path
    parts = path.parts
    marker = "doreco_beja_quantity"
    if marker in parts:
        candidate = dataset_root.joinpath(*parts[parts.index(marker) + 1 :])
        if candidate.is_file():
            return candidate
    candidate = dataset_root / "audio" / path.name
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(reference)


def span_margin(logits: torch.Tensor, start_s: float, end_s: float, ratio_s: float, short_id: int, long_id: int) -> dict:
    lo = max(0, int(np.floor(start_s / ratio_s)))
    hi = min(logits.shape[0], max(lo + 1, int(np.ceil(end_s / ratio_s))))
    posterior = torch.log_softmax(logits[lo:hi], dim=-1)
    short = float(posterior[:, short_id].mean())
    long = float(posterior[:, long_id].mean())
    ids = logits[lo:hi].argmax(dim=-1).tolist()
    return {
        "frames": hi - lo,
        "logprob_short": short,
        "logprob_long": long,
        "margin_long_minus_short": long - short,
        "argmax_long_fraction": float(sum(value == long_id for value in ids) / max(1, len(ids))),
        "argmax_short_fraction": float(sum(value == short_id for value in ids) / max(1, len(ids))),
    }


def auc(records: list[dict]) -> float | None:
    if len({record["label"] for record in records}) < 2:
        return None
    return float(roc_auc_score([record["label"] for record in records], [record["measurement"]["margin_long_minus_short"] for record in records]))


def summarize(records: list[dict], speakers: list[str]) -> dict:
    speaker_disjoint = {}
    for train_speaker in speakers:
        test = [record for record in records if record["speaker"] != train_speaker]
        speaker_disjoint[f"not_{train_speaker}"] = {"n": len(test), "auc": auc(test), "speakers": sorted({record["speaker"] for record in test})}
    return {
        "records": len(records),
        "pooled_auc": auc(records),
        "speaker_disjoint_auc": speaker_disjoint,
        "one_frame_fraction": float(np.mean([record["measurement"]["frames"] <= 1 for record in records])) if records else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--ctc-model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pocket-config", type=Path, help="Optional immutable Pocket config for real/codec calibration.")
    args = parser.parse_args()

    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    ctc_dir = args.ctc_model_dir
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(ctc_dir)
    model = Wav2Vec2ForCTC.from_pretrained(ctc_dir).eval()
    vocab = json.loads((ctc_dir / "vocab.json").read_text())
    short_id = int(vocab["a"])
    long_id = int(vocab["aː"])
    ratio_s = float(model.config.inputs_to_logits_ratio) / 16_000

    mimi = None
    pocket_provenance = None
    if args.pocket_config:
        pocket_root = os.environ.get("UPB_POCKET")
        if pocket_root:
            import sys
            sys.path.insert(0, pocket_root)
        from pocket_tts import TTSModel
        from pocket_tts.modules.stateful_module import init_states
        config = args.pocket_config.expanduser().absolute()
        previous_cwd = Path.cwd()
        os.chdir(config.parent)
        try:
            tts = TTSModel.load_model(config=str(config)).eval()
        finally:
            os.chdir(previous_cwd)
        mimi = (tts.mimi.eval(), init_states)
        pocket_provenance = {
            "config_filename": config.name,
            "model_sha256": sha256(config.parent / "model.safetensors"),
            "tokenizer_sha256": sha256(config.parent / "tokenizer.json"),
        }

    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    records_by_variant = {"real": []}
    if mimi is not None:
        records_by_variant["codec"] = []
    failures = []
    for row in rows:
        try:
            path = resolve_audio(row["audio"], args.dataset_root)
            wave, sample_rate = sf.read(path, dtype="float32")
            if wave.ndim == 2:
                wave = wave.mean(axis=1)
            if sample_rate != 24_000:
                wave = resample_poly(wave, 24_000, sample_rate).astype("float32")
            variants = [("real", wave)]
            if mimi is not None:
                mimi_model, init_states = mimi
                with torch.no_grad():
                    tensor = torch.from_numpy(wave)[None, None]
                    latent = mimi_model.encode_to_latent(tensor).float()
                    steps = int(mimi_model.encoder_frame_rate / mimi_model.frame_rate)
                    state = init_states(mimi_model, batch_size=1, sequence_length=latent.shape[1] * steps + 256)
                    restored = mimi_model.decode_from_latent(latent, state).detach().cpu().numpy().reshape(-1)
                variants.append(("codec", restored[: len(wave)]))
            for variant, variant_wave in variants:
                ctc_wave = resample_poly(variant_wave, 16_000, 24_000).astype("float32")
                with torch.no_grad():
                    logits = model(extractor(ctc_wave, sampling_rate=16_000, return_tensors="pt").input_values).logits[0].cpu()
                for target in row.get("targets", []):
                    measurement = span_margin(logits, float(target["start_s"]), float(target["end_s"]), ratio_s, short_id, long_id)
                    records_by_variant[variant].append({"id": row["id"], "speaker": row["speaker"], "variant": variant, "label": int(target["type"] == "long"), "label_name": target["type"], "measurement": measurement})
        except Exception as exc:
            failures.append({"id": row.get("id"), "error": f"{type(exc).__name__}: {exc}"})

    speakers = sorted({record["speaker"] for record in records_by_variant["real"]})
    result = {
        "status": "CALIBRATION" if mimi is None else "REAL_CODEC_CALIBRATION",
        "evaluator": "facebook/wav2vec2-lv-60-espeak-cv-ft",
        "ctc_model_snapshot": ctc_dir.name,
        "ctc_frame_s": ratio_s,
        "pocket_model": pocket_provenance,
        "metadata": args.metadata.name,
        "records": sum(len(records) for records in records_by_variant.values()),
        "failures": failures,
        "speakers": speakers,
        "variants": {variant: summarize(records, speakers) for variant, records in records_by_variant.items()},
        "interpretation": "Natural annotated spans calibrate the CTC margin; codec reconstruction tests evaluator robustness. A generated endpoint still requires an independent localizer, decoded duration/property validation and neighboring preservation before promotion.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "records": result["records"], "failures": result["failures"], "variants": result["variants"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
