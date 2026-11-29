#!/usr/bin/env python3
"""Exploratory calibration of CTC posterior separation for Spanish r/ɾ.

The spans are produced by an independent CTC forced alignment whose requested
phone sequence comes from transcript IPA.  This is therefore calibration of a
measurement candidate, not independent phonetic ground truth.  The report
keeps every target span, including one-frame spans and low-confidence rows.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

ROOT = Path(os.environ.get("UPB_ROOT", "/root/upb-remote"))
ALIGN = Path(os.environ.get("UPB_ALIGN", str(ROOT / "artifacts/microcorpus_ctc_alignment2/results.json")))
OUT = Path(os.environ.get("UPB_OUT", str(ROOT / "artifacts/microcorpus_ctc_calibration")))
MODEL_NAME = os.environ.get("UPB_CTC_MODEL", "facebook/wav2vec2-lv-60-espeak-cv-ft")
SR = 16000
TARGETS = {"r", "ɾ"}


def read_audio(path):
    path = str(path).replace("/root/upb-remote", str(ROOT))
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SR:
        x = resample_poly(x, SR, sr).astype("float32")
    return np.asarray(x, dtype="float32")


def finite_mean(values):
    values = [float(x) for x in values if math.isfinite(float(x))]
    return sum(values) / len(values) if values else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    alignment = json.loads(ALIGN.read_text())
    processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME).to("cuda").eval()
    ratio_s = float(model.config.inputs_to_logits_ratio) / SR
    token_to_id = {token: int(idx) for token, idx in processor.tokenizer.get_vocab().items()}
    missing = sorted(TARGETS - set(token_to_id))
    if missing:
        raise RuntimeError(f"CTC vocabulary lacks target labels: {missing}")

    spans = []
    row_reports = []
    with torch.no_grad():
        for record in alignment["records"]:
            if record.get("language") != "es":
                continue
            audio = read_audio(record["audio"])
            inputs = processor(audio, sampling_rate=SR, return_tensors="pt").input_values.to("cuda")
            logp = torch.log_softmax(model(inputs).logits[0].float().cpu(), dim=-1)
            row_spans = []
            for span in record.get("target_spans", []):
                label = span.get("token")
                if label not in TARGETS:
                    continue
                lo = max(0, int(math.floor(float(span["start_s"]) / ratio_s)))
                hi = min(logp.shape[0], max(lo + 1, int(math.ceil(float(span["end_s"]) / ratio_s))))
                # Exact aligned span and a small causal-local window are both
                # retained. The window is descriptive, not a new alignment.
                exact = logp[lo:hi].mean(0)
                wlo, whi = max(0, lo - 2), min(logp.shape[0], hi + 2)
                window = logp[wlo:whi].mean(0)
                rid, tid = token_to_id["r"], token_to_id["ɾ"]
                item = {
                    "filename": record["filename"],
                    "speaker": record["speaker"],
                    "label": label,
                    "frames": int(hi - lo),
                    "start_s": float(span["start_s"]),
                    "end_s": float(span["end_s"]),
                    "logit_margin_exact_r_minus_tap": float(exact[rid] - exact[tid]),
                    "logit_margin_window_r_minus_tap": float(window[rid] - window[tid]),
                    "posterior_r_exact": float(exact[rid].exp()),
                    "posterior_tap_exact": float(exact[tid].exp()),
                    "posterior_r_window": float(window[rid].exp()),
                    "posterior_tap_window": float(window[tid].exp()),
                }
                spans.append(item)
                row_spans.append(item)
            row_reports.append({"filename": record["filename"], "speaker": record["speaker"], "spans": row_spans})

    def summarize(key):
        r = [x[key] for x in spans if x["label"] == "r"]
        tap = [x[key] for x in spans if x["label"] == "ɾ"]
        labels = [1] * len(r) + [0] * len(tap)
        values = r + tap
        auc = float(roc_auc_score(labels, values)) if len(set(labels)) == 2 else None
        return {"n_r": len(r), "n_tap": len(tap), "mean_r": finite_mean(r), "mean_tap": finite_mean(tap), "auc": auc}

    result = {
        "status": "EXPLORATORY_CALIBRATION",
        "model": MODEL_NAME,
        "ratio_s": ratio_s,
        "alignment_source": str(ALIGN),
        "alignment_warning": "target labels and spans originate from transcript-IPA CTC forced alignment; this is not independent phonetic ground truth",
        "span_count": len(spans),
        "speakers": sorted({x["speaker"] for x in spans}),
        "exact_margin": summarize("logit_margin_exact_r_minus_tap"),
        "window_margin": summarize("logit_margin_window_r_minus_tap"),
        "one_frame_fraction": sum(x["frames"] == 1 for x in spans) / max(1, len(spans)),
        "spans": spans,
        "rows": row_reports,
        "interpretation": "Posterior separation is a calibration diagnostic only. It cannot certify generated rhotic correctness, especially when aligned spans are one CTC frame and labels are transcript-derived.",
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "span_count", "speakers", "exact_margin", "window_margin", "one_frame_fraction")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
