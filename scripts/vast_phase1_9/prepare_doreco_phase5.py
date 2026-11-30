#!/usr/bin/env python3
"""Extract a compact, phone-boundary-supervised DoReCo quantity corpus.

DoReCo phone and word timestamps are used as supplied.  We keep the original
X-SAMPA labels, the mapping file, source file and relative phone boundaries.
"""
from __future__ import annotations

import csv
import glob
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path("/root/upb-remote")
D = Path(glob.glob(str(ROOT / "datasets/doreco/cldf-datasets-doreco-*/cldf"))[0])
AUDIO = ROOT / "datasets/doreco/audio"
OUT = ROOT / "datasets/doreco_quantity"
TARGET_FILES = {
    "doreco_sout3282_mc_english_kent02_b_part1": "mc_english_kent02_b_part1.wav",
    "doreco_sout3282_mc_english_kent03_b_part2": "mc_english_kent03_b_part2.wav",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = {}
    with (D.parent / "etc/orthography.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            mapping[row["Grapheme"]] = row["IPA"]
    examples = {}
    with (D / "examples.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["Language_ID"] == "sout3282" and r["File_ID"] in TARGET_FILES:
                examples[r["ID"]] = r
    words = {}
    with (D / "words.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["File_ID"] in TARGET_FILES and r["Language_ID"] == "sout3282":
                words[r["wd_ID"]] = r
    phones = {eid: [] for eid in examples}
    for row in csv.DictReader((D / "phones.csv").open(newline="")):
        word = words.get(row["wd_ID"])
        if word and word["Example_ID"] in phones:
            phones[word["Example_ID"]].append(row)
    audio_cache = {}
    for file_id, filename in TARGET_FILES.items():
        arr, sr = sf.read(AUDIO / filename, dtype="float32")
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        audio_cache[file_id] = (np.asarray(arr), int(sr))
    rows = []
    counts = {"long": 0, "short": 0}
    for eid, ex in examples.items():
        phs = sorted(phones[eid], key=lambda r: float(r["start"]))
        usable = [p for p in phs if p["Token_Type"] == "xsampa" and p["ph"] in mapping]
        # English DoReCo uses X-SAMPA I for the short KIT vowel and i: for
        # the long FLEECE vowel; these are a measurable quantity/quality pair.
        targets = [p for p in usable if p["ph"] in {"I", "i:"}]
        if not targets or not usable:
            continue
        # Keep complete annotated examples with a bounded duration.
        start, end = float(ex["start"]), float(ex["end"])
        if not 0.25 <= end - start <= 6.0:
            continue
        file_id = ex["File_ID"]
        arr, sr = audio_cache[file_id]
        lo = max(0, int(start * sr)); hi = min(len(arr), int(end * sr))
        clip = arr[lo:hi]
        if sr != 24000:
            clip = resample_poly(clip, 24000, sr).astype("float32")
        out_audio = OUT / "audio" / file_id
        out_audio.mkdir(parents=True, exist_ok=True)
        wav = out_audio / f"{eid}.wav"
        sf.write(wav, clip, 24000, subtype="PCM_16")
        target_rows = []
        for p in targets:
            typ = "long" if p["ph"] == "i:" else "short"
            target_rows.append({"xsampa": p["ph"], "ipa": mapping[p["ph"]], "type": typ, "start_s": float(p["start"]) - start, "end_s": float(p["end"]) - start, "duration_s": float(p["duration"])})
            counts[typ] += 1
        ipa = " ".join(mapping[p["ph"]] for p in usable)
        rows.append({"id": eid, "language": "eng", "source_language": "English (Southern England)", "file_id": file_id, "speaker": "kent02" if "kent02" in file_id else "kent03", "source_audio": str(AUDIO / TARGET_FILES[file_id]), "audio": str(wav), "start_s": start, "end_s": end, "duration_s": end - start, "ipa": ipa, "targets": target_rows, "annotation": "DoReCo 2.0 phone tier, X-SAMPA converted via orthography.tsv", "license_note": "DoReCo contribution license must be retained with source citation"})
    rows.sort(key=lambda r: r["id"])
    # Speaker-disjoint split: kent02 train, kent03 heldout.
    for r in rows:
        r["split"] = "train" if r["speaker"] == "kent02" else "test"
    (OUT / "metadata.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (OUT / "summary.json").write_text(json.dumps({"status": "COMPLETE", "rows": len(rows), "target_counts": counts, "mapping": str(D.parent / "etc/orthography.tsv"), "source_files": list(TARGET_FILES.values()), "limitations": ["two English speakers/files", "target is /i/ versus /i:/ only", "DoReCo labels are fieldwork annotations; inspect outliers", "no claim of Mixed23 competence yet"]}, indent=2) + "\n")
    print(json.dumps({"rows": len(rows), "target_counts": counts}, indent=2))


if __name__ == "__main__":
    main()
