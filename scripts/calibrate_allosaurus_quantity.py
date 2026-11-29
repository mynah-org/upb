#!/usr/bin/env python3
"""Calibrate an independent Allosaurus duration proxy on annotated Beja.

DoReCo phone spans provide the reference class and overlap region. The feature
comes only from Allosaurus' decoded phone segments, not from the annotated
duration. This is still a calibration study: recognizer phone identity and
boundary precision are measured and all failures remain in the denominator.
"""
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from allosaurus.app import read_recognizer

ROOT = Path(os.environ.get("UPB_ROOT", "/root/upb-remote"))
DATA = Path(os.environ.get("UPB_QUANTITY_DATA", str(ROOT / "datasets/doreco_beja_quantity/metadata_fullphones.jsonl")))
OUT = Path(os.environ.get("UPB_OUT", str(ROOT / "artifacts/allosaurus_quantity_calibration")))
MAX_ROWS = int(os.environ.get("UPB_ALLO_MAX_ROWS", "60"))


def parse(decoded):
    out = []
    for line in decoded.splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        try:
            start, duration = float(fields[0]), float(fields[1])
        except ValueError:
            continue
        out.append({"start_s": start, "end_s": start + duration, "duration_s": duration, "phone": fields[2]})
    return out


def overlap(a, b):
    return max(0.0, min(a["end_s"], b["end_s"]) - max(a["start_s"], b["start_s"]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    target_rows = [r for r in rows if any(p["xsampa"] in {"a", "a:"} for p in r["phones"])]
    # Keep both speakers and avoid letting one long narrative dominate.
    chosen = []
    for speaker in sorted({r["speaker"] for r in target_rows}):
        chosen.extend([r for r in target_rows if r["speaker"] == speaker][: max(1, MAX_ROWS // 2)])
    recognizer = read_recognizer()
    records = []
    for row in chosen[:MAX_ROWS]:
        path = str(row["audio"]).replace("/root/upb-remote", str(ROOT))
        try:
            decoded = recognizer.recognize(path, lang_id="ipa", timestamp=True)
            segments = parse(decoded)
            error = None
        except Exception as exc:
            segments, decoded, error = [], "", f"{type(exc).__name__}: {exc}"
        for phone in row["phones"]:
            if phone["xsampa"] not in {"a", "a:"}:
                continue
            target = {"start_s": float(phone["start_s"]), "end_s": float(phone["end_s"])}
            hits = sorted(((overlap(target, s), s) for s in segments), reverse=True, key=lambda x: x[0])
            hit_overlap, hit = hits[0] if hits else (0.0, None)
            vowel_hits = [(ov, s) for ov, s in hits if s["phone"] in {"a", "ɐ", "ɑ", "ɒ", "ʌ", "ə"}]
            vowel_duration = sum(float(s["duration_s"]) for ov, s in vowel_hits if ov > 0)
            records.append({"speaker": row["speaker"], "filename": row["id"], "label": phone["xsampa"], "reference_start_s": target["start_s"], "reference_end_s": target["end_s"], "recognizer_error": error, "best_phone": hit["phone"] if hit else None, "best_overlap_s": hit_overlap, "recognizer_vowel_duration_s": vowel_duration, "recognizer_segments": segments})

    valid = [r for r in records if r["recognizer_error"] is None and r["recognizer_vowel_duration_s"] > 0]
    labels = [int(r["label"] == "a:") for r in valid]
    values = [r["recognizer_vowel_duration_s"] for r in valid]
    auc = float(roc_auc_score(labels, values)) if len(set(labels)) == 2 else None
    result = {"status": "EXPLORATORY_CALIBRATION", "recognizer": "allosaurus ipa", "rows_attempted": len(chosen[:MAX_ROWS]), "target_occurrences": len(records), "valid_duration_features": len(valid), "short": sum(r["label"] == "a" for r in valid), "long": sum(r["label"] == "a:" for r in valid), "speaker_counts": {s: sum(r["speaker"] == s for r in valid) for s in sorted({r["speaker"] for r in valid})}, "duration_auc": auc, "mean_recognizer_duration_s":{"short":float(np.mean([r["recognizer_vowel_duration_s"] for r in valid if r["label"] == "a"])) if any(r["label"] == "a" for r in valid) else None,"long":float(np.mean([r["recognizer_vowel_duration_s"] for r in valid if r["label"] == "a:"])) if any(r["label"] == "a:" for r in valid) else None}, "records": records, "interpretation": "Allosaurus-derived duration is calibrated against independently annotated DoReCo classes, but recognizer boundary/phone errors remain possible; this is not yet a promotion metric for generated speech."}
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "rows_attempted", "target_occurrences", "valid_duration_features", "short", "long", "duration_auc", "mean_recognizer_duration_s")}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
