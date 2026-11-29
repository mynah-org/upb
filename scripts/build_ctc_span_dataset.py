#!/usr/bin/env python3
"""Convert only valid independent CTC alignments into an explicit-span manifest."""
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("UPB_ROOT", "/root/upb-remote"))
ALIGN = Path(os.environ.get("UPB_ALIGN", str(ROOT / "artifacts/microcorpus_ctc_alignment2/results.json")))
OUT = Path(os.environ.get("UPB_OUT", str(ROOT / "datasets/microcorpus_ctc_spans")))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = json.loads(ALIGN.read_text())["records"]
    speakers = sorted({r["speaker"] for r in records})
    test_speakers = set(speakers[-max(1, len(speakers) // 3):])
    rows = []
    for r in records:
        if r["alignment"].get("status") != "OK":
            continue
        phones = [{"xsampa": s["token"], "ipa": s["token"], "start_s": s["start_s"], "end_s": s["end_s"]} for s in r["alignment"]["spans"]]
        rows.append({"id": f"{r['language']}-{r['filename']}", "language": r["language"], "speaker": r["speaker"], "audio": r["audio"], "ipa": " ".join(s["token"] for s in r["alignment"]["spans"]), "phones": phones, "split": "test" if r["speaker"] in test_speakers else "train", "alignment_score": r["alignment"]["score"], "alignment_provenance": "facebook/wav2vec2-lv-60-espeak-cv-ft constrained CTC; transcript IPA sequence; exploratory"})
    with (OUT / "metadata_fullphones.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / "summary.json").write_text(json.dumps({"rows": len(rows), "speakers": speakers, "test_speakers": sorted(test_speakers), "splits": Counter(r["split"] for r in rows), "target_counts": {t: sum(1 for r in rows for p in r["phones"] if p["xsampa"] == t) for t in ("r", "ɾ")}, "interpretation": "Only independent CTC-valid rows are included; spans are exploratory and must not be treated as manually verified phone ground truth."}, indent=2, ensure_ascii=False) + "\n")
    print((OUT / "summary.json").read_text())


if __name__ == "__main__": main()
