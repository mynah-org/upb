#!/usr/bin/env python3
"""Select a small speaker-separated FLEURS Spanish/Italian IPA corpus.

This is transcript-first and keeps source metadata. It intentionally writes
utterance-level manifests without fabricated word alignments; the resulting
adaptation is documented as whole-utterance supervision.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path("/root/upb-remote/datasets")
OUT = ROOT / "microcorpus"
TARGETS = {
    "es": {"tsv": ROOT / "fleurs_es419/data/es_419/test.tsv", "tar": ROOT / "fleurs_es419/data/es_419/audio/test.tar.gz", "lang": "es-la"},
    "it": {"tsv": ROOT / "fleurs_it/data/it_it/test.tsv", "tar": ROOT / "fleurs_it/data/it_it/audio/test.tar.gz", "lang": "it"},
}


def ipa(text: str, voice: str) -> str:
    p = subprocess.run(["espeak-ng", "-q", "-v", voice, "--ipa=3", text], check=True, capture_output=True, text=True)
    return " ".join(p.stdout.strip().split())


def split_for(speaker: str) -> str:
    # Stable speaker split, independent of row order.
    n = int(hashlib.sha256(speaker.encode()).hexdigest()[:8], 16) % 10
    return "test" if n == 0 else "dev" if n == 1 else "train"


def load_rows(lang: str, cfg: dict) -> list[dict]:
    rows = []
    with cfg["tsv"].open() as f:
        for r in csv.reader(f, delimiter="\t"):
            if len(r) != 7:
                continue
            speaker, filename, transcript, normalized, _, samples, gender = r
            phon = ipa(transcript, cfg["lang"])
            n_r, n_tap = phon.count("r"), phon.count("ɾ")
            kind = "trill" if n_r else "tap" if n_tap else "control"
            rows.append({"language": lang, "speaker": speaker, "filename": filename, "transcript_original": transcript, "ipa": phon + ".", "gender": gender, "samples": int(samples), "split": split_for(speaker), "kind": kind, "n_r": n_r, "n_tap": n_tap, "source": "google/fleurs", "source_config": cfg["tsv"].parent.name, "license": "CC-BY-4.0"})
    return rows


def choose(rows: list[dict]) -> list[dict]:
    selected = []
    # Keep training compact but enriched: target rows first, then controls.
    for split, limits in [("train", {"trill": 80, "tap": 50, "control": 20}), ("dev", {"trill": 15, "tap": 10, "control": 5}), ("test", {"trill": 15, "tap": 10, "control": 5})]:
        used = {k: 0 for k in limits}
        for row in rows:
            if row["split"] != split or used[row["kind"]] >= limits[row["kind"]]:
                continue
            selected.append(row); used[row["kind"]] += 1
    return selected


def main() -> None:
    all_selected = []
    for lang, cfg in TARGETS.items():
        all_selected.extend(choose(load_rows(lang, cfg)))
    audio_root = OUT / "audio"
    for lang in TARGETS:
        (audio_root / lang).mkdir(parents=True, exist_ok=True)
    for lang, cfg in TARGETS.items():
        names = {"test/" + r["filename"] for r in all_selected if r["language"] == lang}
        with tarfile.open(cfg["tar"], "r:gz") as tf:
            members = {m.name: m for m in tf if m.name in names}
            for r in [x for x in all_selected if x["language"] == lang]:
                m = members["test/" + r["filename"]]
                target = audio_root / lang / r["filename"]
                with tf.extractfile(m) as src, target.open("wb") as dst:
                    dst.write(src.read())
                r["path"] = str(target)
    for r in all_selected:
        r["audio"] = r.pop("path")
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ["train", "dev", "test"]:
        with (OUT / f"{split}.jsonl").open("w") as f:
            for r in all_selected:
                if r["split"] == split:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "selection.json").write_text(json.dumps({"dataset": "google/fleurs", "license": "CC-BY-4.0", "rows": all_selected, "selection": "speaker-hash split; enriched for espeak r/ɾ; no word alignments fabricated"}, ensure_ascii=False, indent=2) + "\n")
    from collections import Counter
    print("rows", len(all_selected), Counter((r["language"], r["split"], r["kind"]) for r in all_selected))


if __name__ == "__main__":
    main()
