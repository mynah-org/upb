#!/usr/bin/env python3
"""CPU codec round trip using the trainer's Mimi instance.

This worker-side utility writes only under its requested audit directory. It
does not touch a generation directory, checkpoint, queue, or source audio.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--panel", action="append", required=True, metavar="NAME=MANIFEST_JSONL")
    args = ap.parse_args(argv)
    audit_root = Path.home() / "upb-runtime" / "audit" / "measures_20261213"
    out_resolved = args.out_dir.expanduser().resolve()
    if audit_root.resolve() not in out_resolved.parents and out_resolved != audit_root.resolve():
        raise SystemExit("output must remain under ~/upb-runtime/audit/measures_20261213/")
    try:
        import numpy as np
        import soundfile as sf
        import torch
        import sys
        sys.path.insert(0, os.environ["UPB_REPO"])
        sys.path.insert(0, os.environ["UPB_POCKET_ROOT"])
        from pocket_tts.data.audio_utils import convert_audio
        from pocket_tts.modules.stateful_module import increment_steps, init_states
        from upbn.train import make_model
    except Exception as exc:
        raise SystemExit(f"codec dependencies unavailable: {type(exc).__name__}: {exc}")
    foundation = Path(os.environ["UPB_FOUNDATION"])
    pocket_root = Path(os.environ["UPB_POCKET_ROOT"])
    device = torch.device("cpu")
    model, mimi = make_model(foundation, pocket_root, 1, device)
    del model
    mimi.eval()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out_dir / "wav"
    wav_dir.mkdir(exist_ok=True)
    rows = {}
    panel_names = defaultdict(set)
    for spec in args.panel:
        panel, path = spec.split("=", 1)
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            name = str(row["filename"])
            if name in rows and rows[name] != row:
                raise SystemExit(f"same filename has different reference content or metadata: {name}")
            rows[name] = row
            panel_names[name].add(panel)
    records, manifest = [], []
    ratio = int(round(float(mimi.encoder_frame_rate) / float(mimi.frame_rate)))
    wav_names = {}
    for n, name in enumerate(sorted(rows)):
        row = rows[name]
        x, sr = sf.read(str(row["audio"]), dtype="float32", always_2d=True)
        wav = convert_audio(torch.from_numpy(x.T.copy()).mean(0, keepdim=True), sr, 24000, 1).clamp(-1, 1)
        with torch.no_grad():
            lat = mimi.encode_to_latent(wav[None].to(device)).float()
            state = init_states(mimi, 1, (int(lat.shape[1]) + 2) * ratio)
            decoded = mimi.decode_from_latent(lat, state)
            increment_steps(mimi, state, increment=ratio * int(lat.shape[1]))
        outwav = decoded[0, 0].detach().float().cpu().numpy()
        wav_name = safe_name(name) + ".wav"
        if wav_name in wav_names and wav_names[wav_name] != name:
            raise SystemExit(f"sanitized WAV name collision: {wav_names[wav_name]} and {name}")
        wav_names[wav_name] = name
        wav_path = wav_dir / wav_name
        sf.write(str(wav_path), outwav, 24000, subtype="PCM_16")
        clean = {k: v for k, v in row.items() if k not in {"prompt_audio", "prompt_ipa", "prompt_filename"}}
        clean.update({"filename": name, "audio": str(Path(row["audio"]).resolve()), "panel": sorted(panel_names[name])})
        manifest.append(clean)
        records.append({"condition": "upb_true_cfg2", "filename": name, "language": row["language"],
                        "ipa": row["ipa"], "seed": 11, "wav_file": str(wav_path.resolve()),
                        "frames": int(lat.shape[1]), "duration_s": len(outwav) / 24000.0,
                        "hit_max_frames": False})
        if n % 50 == 0:
            print(f"{n}/{len(rows)}", flush=True)
    result = {"schema": "upb-native-free-running/1", "status": "COMPLETE", "records": records,
              "references": [{"filename": r["filename"], "language": r["language"], "ipa": r["ipa"], "audio": r["audio"]} for r in manifest],
              "effective_config": {"codec_round_trip": True, "sample_rate": 24000, "panels": sorted({p for values in panel_names.values() for p in values})},
              "source_sha256": {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for _, path in (x.split("=", 1) for x in args.panel)}}
    (args.out_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "eval_manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in manifest), encoding="utf-8")
    recognition = {"schema": "upb-native-free-running-recognition-input/1", "source": str(args.out_dir / "results.json"),
                   "references": result["references"], "records": []}
    for r in manifest:
        name = r["filename"]
        for condition, path in (("real", r["audio"]), ("codec", str((wav_dir / (safe_name(name) + ".wav")).resolve()))):
            recognition["records"].append({"condition": condition, "filename": name, "language": r["language"],
                                            "ipa": r["ipa"], "seed": 11, "file": path,
                                            "frames": None, "hit_max_frames": False})
    (args.out_dir / "recognition_input.json").write_text(json.dumps(recognition, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "rows": len(rows), "audio": str(wav_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

