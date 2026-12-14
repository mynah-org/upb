#!/usr/bin/env python3
"""Prepare the shipped WAV sample manifest from a public listening pack.

This keeps the release staging contract (``audio/*.wav`` plus ``voices/*.wav``)
separate from the richer listening pack.  FLAC generated renders are decoded and
written as PCM16 WAV; this is lossless with respect to the PCM samples and the
standalone loader's output format.  Corpus reference audio is intentionally not
copied into the HF release sample directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-sha256", required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {a.out}")
    import soundfile as sf

    index = json.loads((a.pack / "INDEX.json").read_text(encoding="utf-8"))
    a.out.mkdir(parents=True)
    (a.out / "audio").mkdir()
    (a.out / "voices").mkdir()
    voices = {}
    for voice in index["counts"]["voices"]:
        src = a.pack / "prompts" / "cross_lingual" / voice
        dst = a.out / "voices" / voice
        shutil.copy2(src, dst)
        voices[voice] = {"sha256": sha256(dst), "source": "kyutai/tts-voices, voice-donations (CC0)"}
    items = []
    for item in index["items"]:
        for render in item["renders"]:
            voice = render["voice"]
            stem = f"{item['id']}__{Path(voice).stem}"
            dst = a.out / "audio" / f"{stem}.wav"
            x, sr = sf.read(str(a.pack / render["path"]), dtype="float32", always_2d=False)
            sf.write(str(dst), x, sr, format="WAV", subtype="PCM_16")
            info = dict(render.get("generation") or {})
            info.setdefault("frames", None)
            info["stopped_by_eos"] = info.get("stop_type") == "eos"
            info["hit_max_frames"] = info.get("stop_type") == "cap"
            info["duration_s"] = float(render.get("seconds") or 0.0)
            items.append({
                "file": f"audio/{dst.name}",
                "language": item["language"],
                "ipa": item["ipa"],
                "panel_item": item["id"],
                "source_corpus": item["dataset"]["name"],
                "source_id": item["source_id"],
                "text": item["text"],
                "text_status": item["text_status"],
                "voice": voice,
                "seconds": round(float(sf.info(str(dst)).duration), 3),
                "info": info,
                "sha256": sha256(dst),
            })
    manifest = {
        "schema": "upb-release-samples/1",
        "release": "v0.2.0-preview.1",
        "model_sha256": a.model_sha256,
        "settings": index.get("settings", {}),
        "device": "cpu float32; renders inherited from the 2026-12-13 standalone pack",
        "voices": voices,
        "items": items,
        "notes": [
            "Main release samples are default inference only; punctuation-split is excluded.",
            "References and their licences are documented in the separate public listening pack, not copied here.",
            "ASR, recognised IPA, WER, CER and phonetic error are not measured for these sample rows.",
        ],
    }
    (a.out / "SAMPLES.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(a.out), "items": len(items), "voices": sorted(voices), "files": len(list(a.out.rglob("*")))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
