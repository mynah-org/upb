#!/usr/bin/env python3
"""Recognised phones of REAL recordings, one row per recording.

The recognition scorer keeps only the per-language floor of its real-speech pass. Feature-level calibration
(`stit.phonetics.calibrate`: may this recogniser judge length / clicks / affricates ... in this language?) needs
the rows. Same recogniser, same decoding and the same phone segmentation as `score_recognition.py` (imported, not
copied). Rows whose audio is missing are an error, not skipped.

usage: [DEVICE=cpu] real_rows.py OUT.jsonl CTC_MODEL_DIR SCORER_BIN_DIR MANIFEST [MANIFEST ...]
"""
import json
import os
import sys
from pathlib import Path

out, ctc, scorer_bin = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(scorer_bin))
import score_recognition as S  # noqa: E402

if out.exists():
    raise SystemExit(f"refusing to overwrite {out}")
transcribe = S.load_recogniser(ctc, os.environ.get("DEVICE", "cuda"))
seen, n = set(), 0
tmp = out.with_suffix(".tmp")
with tmp.open("w", encoding="utf-8") as f:
    for manifest in sys.argv[4:]:
        for line in Path(manifest).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["filename"] in seen:
                continue
            seen.add(row["filename"])
            audio = Path(row["audio"])
            if not audio.is_file():
                raise SystemExit(f"missing audio {audio}")
            f.write(json.dumps({"key": row["filename"], "lang": row["language"], "ref": S.phone_string(row["ipa"]),
                                "hyp": transcribe(audio), "source": Path(manifest).name}, ensure_ascii=False) + "\n")
            n += 1
tmp.rename(out)
print(json.dumps({"status": "COMPLETE", "rows": n, "out": str(out)}))
