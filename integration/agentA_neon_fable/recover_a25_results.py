#!/usr/bin/env python3
"""Recover A25's manifest from completed WAVs after PosixPath serialization failure."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import soundfile as sf

CASES = {
    "trill_a": ("aˈra", "trill"),
    "tap_a": ("aˈɾa", "tap"),
    "trill_geminate_notation": ("aˈrːa", "trill_requested_through_geminate_notation"),
    "trill_e": ("eˈre", "trill"),
    "tap_e": ("eˈɾe", "tap"),
    "trill_o": ("oˈro", "trill"),
}

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

run_dir = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else run_dir / "results_recovered.json"
wav_root = run_dir / "wav"
voice_paths = {
    "alba": "/home/gabriele/upb-remote-evacuation-20261129/upb-remote/voices/alba-mackenna/casual.wav",
    "announcer": "/home/gabriele/upb-remote-evacuation-20261129/upb-remote/voices/alba-mackenna/announcer.wav",
}
records = []
missing = []
for path in sorted(wav_root.glob("*.wav")):
    stem = path.stem
    label, rest = stem.split("_", 1)
    case_id, seed_text = rest.rsplit("_s", 1)
    seed = int(seed_text)
    if case_id not in CASES or label not in voice_paths:
        missing.append(path.name)
        continue
    info = sf.info(path)
    text, requested = CASES[case_id]
    records.append({
        "voice": label,
        "voice_path": voice_paths[label],
        "voice_sha256": digest(Path(voice_paths[label])) if Path(voice_paths[label]).is_file() else None,
        "case_id": case_id,
        "text": text,
        "requested_property": requested,
        "seed": seed,
        "file": f"wav/{path.name}",
        "samples": int(info.frames),
        "sample_rate": int(info.samplerate),
        "duration_s": float(info.frames / info.samplerate),
    })
payload = {
    "status": "RECOVERED_FROM_FAILED_RUN",
    "experiment": "A25-cross-language-relabel-probe",
    "source_run": str(run_dir),
    "source_provenance_status": "FAILED_POSIXPATH_SERIALIZATION",
    "model_sha256": "08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e",
    "tokenizer_sha256": "d2acc81a40a124ed3030ddfc20baf96a9c817378d71e713e1f53398261f7d66f",
    "guided": {"cfg": 1.0, "temperature": 0.3, "eos_threshold": -4.0, "eos_countdown": 1, "lsd_steps": 1},
    "records": records,
    "completeness": {"expected": 24, "recovered": len(records), "missing_or_unparsed": missing},
    "interpretation": "Recovered WAV manifest only; relabel accessibility is not phonetic evidence without independent class-blind acoustic, free-recognition or listening validation.",
}
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"status": payload["status"], "records": len(records), "missing": missing}, ensure_ascii=False))
