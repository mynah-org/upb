#!/usr/bin/env python3
"""Small word-timestamp audit using Whisper-timestamped.

Word timestamps are alignment evidence, not phone boundaries.  The script
keeps the ASR transcript, confidence and unmatched words so a later local
objective can treat the interval as uncertain rather than fabricated.
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

import whisper_timestamped as whisper

ROOT = Path("/root/upb-remote")
DATA = ROOT / "datasets/microcorpus"
OUT = ROOT / "artifacts/phase4_word_alignment"


def norm(s: str) -> str:
    return re.sub(r"[^a-zàèéìòóùüñç]", "", s.lower())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("train", "dev", "test"):
        for line in (DATA / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["language"] == "es" and row.get("n_r", 0) > 0:
                rows.append(row)
            elif row["language"] == "it" and "ː" in row["ipa"]:
                rows.append(row)
    es_rows = [r for r in rows if r["language"] == "es"][:2]
    it_rows = [r for r in rows if r["language"] == "it"][:2]
    rows = es_rows + it_rows
    model = whisper.load_model("tiny", device="cuda")
    records = []
    for row in rows:
        language = "es" if row["language"] == "es" else "it"
        result = whisper.transcribe(
            model,
            row["audio"],
            language=language,
            task="transcribe",
            beam_size=3,
            best_of=3,
            condition_on_previous_text=False,
            vad=False,
        )
        words = [w for seg in result.get("segments", []) for w in seg.get("words", [])]
        ref = [norm(x) for x in row["transcript_original"].split()]
        hyp = [norm(w.get("text", "")) for w in words]
        matcher = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
        matched = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for ri, hj in zip(range(i1, i2), range(j1, j2)):
                    w = words[hj]
                    matched.append({"reference": row["transcript_original"].split()[ri], "word": w.get("text"), "start": w.get("start"), "end": w.get("end"), "confidence": w.get("confidence")})
        records.append({
            "language": language, "split": row["split"], "filename": row["filename"],
            "audio": row["audio"], "reference": row["transcript_original"],
            "asr_text": result.get("text", ""), "reference_word_count": len(ref),
            "asr_word_count": len(hyp), "matched_word_count": len(matched),
            "matched_fraction": len(matched) / max(1, len(ref)), "matched_words": matched,
            "segments": result.get("segments", []),
            "interpretation": "word-level timestamps only; not phone alignment or independent acoustic ground truth",
        })
    (OUT / "results.json").write_text(json.dumps({"status": "COMPLETE", "records": records}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps([{k: r[k] for k in ("language", "filename", "matched_fraction", "matched_word_count")} for r in records], indent=2))


if __name__ == "__main__":
    main()
