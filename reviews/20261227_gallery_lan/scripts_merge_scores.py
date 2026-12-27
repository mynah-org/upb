#!/usr/bin/env python3
"""Merge Gallery27 scores.jsonl into a pool JSONL (worker CPU).

Sets per row: recognised_ipa (ZIPA phones), recognised_per,
recognised_source ("zipa-small-crctc-500k via stit.phonetics (Gallery27
scoring pass)"), asr_transcript (Omni), tts_calibrated=True only when the
ZIPA floor for the language is valid (<=0.40; en/es/it/sw/xh at pass time),
plus diagnostic extras under measures["gallery27_scores"] (validity flags,
floors, WER/CER). content_calibrated is never set (Omni uncalibrated).

usage: scripts_merge_scores.py POOL.jsonl SCORES.jsonl OUT.jsonl
"""
import json
import sys
from pathlib import Path


def main():
    pool_path, scores_path, out_path = map(Path, sys.argv[1:4])
    scores = {}
    for ln in scores_path.open():
        if ln.strip():
            r = json.loads(ln)
            scores[r["id"]] = r
    rows = [json.loads(l) for l in pool_path.open() if l.strip()]
    n_hit = 0
    for r in rows:
        # pool_licensed stored measures as a repr string; normalise to dict
        if isinstance(r.get("measures"), str):
            try:
                r["measures"] = eval(r["measures"])  # noqa: S307 - own pool file
            except Exception:
                r["measures"] = {}
        sc = scores.get(r["id"])
        if not sc:
            continue
        n_hit += 1
        if sc.get("recognised_ipa"):
            r["recognised_ipa"] = sc["recognised_ipa"]
            r["recognised_source"] = "zipa-small-crctc-500k (onnx, ctc-greedy) via stit.phonetics; Gallery27 scoring pass (STIT 8b9631f)"
        if sc.get("per") is not None:
            r["recognised_per"] = sc["per"]
        if sc.get("per_valid"):
            r["tts_calibrated"] = True
        if sc.get("asr_transcript") is not None:
            r["asr_transcript"] = sc["asr_transcript"]
        meas = r.get("measures")
        if isinstance(meas, str):
            try:
                meas = eval(meas)  # pool_licensed stored measures as repr text
            except Exception:
                meas = {}
        meas = dict(meas or {})
        meas["gallery27_scores"] = {
            "per_validity": sc.get("per_validity"),
            "per_floor": sc.get("per_floor"),
            "wer_vs_target": sc.get("wer_vs_target"),
            "cer_vs_target": sc.get("cer_vs_target"),
            "asr_validity": sc.get("asr_validity"),
            "zipa_status": sc.get("status"),
        }
        r["measures"] = meas
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"merged {n_hit}/{len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
