#!/usr/bin/env python3
"""Write a synthetic *plumbing* fixture: WAVs + manifests.

This exists so the full pipeline (manifest -> prompt contract -> Mimi cache ->
teacher-forced stack -> training step -> evaluation -> checkpoint) can be
exercised on CPU without a speech corpus.  The signals are tones and filtered
noise, so **no scientific result may come from this fixture**; the manifests it
writes are labelled ``synthetic_plumbing_fixture`` and every experiment report
carries the manifest fingerprint, so a synthetic run cannot be mistaken for a
real one.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import soundfile as sf


IPA = [
    ("es", "aˈɾa"), ("es", "ˈperːo"), ("es", "ˈkaɾa"), ("es", "ˈt͡ʃiko"),
    ("it", "ˈkaːro"), ("it", "ˈkarːo"), ("it", "ˈfato"), ("it", "ˈfatːo"),
    ("en", "ˈbɪt"), ("en", "ˈbiːt"), ("de", "ˈʃtaːt"), ("fr", "ˈpɔ̃"),
    ("cs", "ˈr̝eka"), ("zu", "ˈɮa"), ("yo", "ba\u0301"), ("it", "ˈvɔʎʎo"),
    ("es", "aˈra"), ("it", "ˈd͡ʒorno"), ("en", "ˈθɪŋ"), ("fr", "ˈnɥi"),
]


def tone(path: Path, seconds: float, frequency: float, sample_rate: int = 16000) -> None:
    frames = int(seconds * sample_rate)
    data = [0.25 * math.sin(2 * math.pi * frequency * i / sample_rate) for i in range(frames)]
    sf.write(str(path), data, sample_rate, subtype="PCM_16")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--speakers", type=int, default=4)
    parser.add_argument("--per-speaker", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=1.6)
    parser.add_argument("--prompt-seconds", type=float, default=0.8)
    args = parser.parse_args()
    out = Path(args.out)
    audio = out / "wav"
    audio.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    files: dict[str, list[dict]] = {}
    for speaker in range(args.speakers):
        rows = []
        for take in range(args.per_speaker):
            # only the first six strings, so every dev string also occurs in
            # train: this fixture is about plumbing, not about OOV behaviour
            language, ipa = IPA[(speaker * 2 + take) % 6]
            path = audio / f"spk{speaker}_{take}.wav"
            tone(path, args.seconds, 140.0 + 17.0 * speaker + 3.0 * take)
            rows.append({"audio": str(path), "ipa": ipa, "language": language,
                         "speaker": f"s{speaker}", "transcript": ipa, "synthetic": True,
                         "duration": args.seconds})
        files[f"s{speaker}"] = rows
    # the last speaker is held out entirely: the disjointness check must pass
    names = sorted(files)
    train = [row for speaker in names[:-1] for row in files[speaker]]
    dev = list(files[names[-1]])
    for name, rows in (("train", train), ("dev", dev)):
        path = out / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        meta = {"kind": "synthetic_plumbing_fixture", "rows": len(rows),
                "note": "tones, not speech: plumbing only, never a scientific result",
                "prompt_seconds": args.prompt_seconds}
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"train": len(train), "dev": len(dev), "out": str(out)}, indent=1))


if __name__ == "__main__":
    main()
