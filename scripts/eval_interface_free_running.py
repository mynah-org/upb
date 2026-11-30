#!/usr/bin/env python3
"""Run the trained interface residuals through the historical guided decoder.

This is a paired free-running artifact, not a promotion evaluator: it records
baseline/atomic/factorized WAVs on held-out microcorpus rows, independent voice
prompts and matched seeds. Acoustic realization, recognition and preservation
audits consume the manifest separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import safetensors.torch
import soundfile as sf
import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def features(span: str, language: str, names: list[str]) -> list[float]:
    s = span
    f = {key: 0.0 for key in names}
    groups = {
        "place_labial": "pbmɸβ", "place_coronal": "tdsznrlɾɹʃʒ",
        "place_dorsal": "kgŋxɣ", "place_pharyngeal": "ʕħʢʜ",
        "manner_stop": "pbtdkg", "manner_fricative": "fvs zʃʒxɣhθð",
        "manner_nasal": "mnŋɲ", "manner_liquid": "lrɹʎjɰ",
    }
    for key, chars in groups.items():
        if any(c in s for c in chars): f[key] = 1.0
    if "ɾ" in s: f["manner_tap"] = 1.0
    if "r" in s and "ɾ" not in s: f["manner_trill"] = 1.0
    for key, chars in (("voice", "bdg vzʒɣ"), ("aspiration", "ʰ"), ("nasalization", "̃"),
                       ("labialization", "ʷ"), ("palatalization", "ʲ"), ("pharyngealization", "ˤˁ"),
                       ("vowel_high", "ieyɪʏ"), ("vowel_low", "aɑæ"), ("vowel_back", "uoɯɤ"),
                       ("vowel_round", "uoyøʊʏ"), ("length", "ːˑ"), ("stress_primary", "ˈ"),
                       ("stress_secondary", "ˌ"), ("tone", "˥˦˧˨˩")):
        if any(c in s for c in chars): f[key] = 1.0
    f["language_es"] = float(language == "es")
    f["language_it"] = float(language == "it")
    return [f[key] for key in names]


def interface(tokenizer, text: str, language: str, atom_ids: dict[str, int], names: list[str]):
    enc = tokenizer.tokenizer.encode(text)
    atoms, feats = [], []
    for start, end in enc.offsets:
        span = text[start:end] if end > start else ""
        key = span or "<empty>"
        atoms.append(atom_ids.get(key, 1))
        feats.append(features(span, language, names))
    return torch.tensor(enc.ids), torch.tensor(atoms), torch.tensor(feats, dtype=torch.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--training-result", type=Path, required=True)
    ap.add_argument("--voice", type=Path, action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wav_root = args.out.parent / "wav"
    wav_root.mkdir(parents=True, exist_ok=True)
    train_result = json.loads(args.training_result.read_text())
    names = train_result["feature_names"]
    atom_ids = train_result.get("atomic_ids", {})
    rows = [json.loads(x) for x in (args.data_dir / "test.jsonl").read_text().splitlines()[:8]]

    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes.batch import PhonemeBatchTTS

    adapters = {"baseline": None}
    for arm in ("atomic", "factorized"):
        path = args.training_result.parent / f"{arm}_interface.safetensors"
        adapters[arm] = safetensors.torch.load_file(str(path), device="cuda")["weight"]
    voices = [(label, path) for label, path in args.voice]
    records = []
    for arm, weight in adapters.items():
        tts = PhonemeBatchTTS.load(args.model_dir, device="cuda", tokenizer=str(args.model_dir / "tokenizer.json"),
                                   n_bins=4006, temp=0.3, cfg=1.0, eos_threshold=-4.0, eos_countdown=1,
                                   n_steps=1, max_frames=375, voice_sec=5.0)
        original_forward = tts.flow.conditioner.forward
        current = {"atoms": None, "features": None}
        if not atom_ids:
            for manifest_name in ("train.jsonl", "dev.jsonl"):
                for line in (args.data_dir / manifest_name).read_text().splitlines()[:16 if manifest_name == "train.jsonl" else 8]:
                    row = json.loads(line)
                    enc = tts.flow.conditioner.tokenizer.tokenizer.encode(row["ipa"])
                    for start, end in enc.offsets:
                        atom_ids.setdefault(row["ipa"][start:end] or "<empty>", len(atom_ids) + 2)
        if weight is not None:
            dim = tts.flow.conditioner.embed.embedding_dim
            if arm == "atomic":
                adapter = torch.nn.Embedding(weight.shape[0], dim, padding_idx=0).cuda()
            else:
                adapter = torch.nn.Linear(weight.shape[1], dim, bias=False).cuda()
            adapter.weight.data.copy_(weight)
            def routed(tokens, _original=original_forward, _adapter=adapter, _arm=arm):
                y = _original(tokens)
                delta = _adapter(current["atoms"] if _arm == "atomic" else current["features"])
                return y + delta.to(y.dtype)
            tts.flow.conditioner.forward = routed
        def custom_tokens(ipa: str, _tok=tts.flow.conditioner.tokenizer):
            ids, atoms, feats = interface(_tok, ipa, current.get("language", "es"), atom_ids, names)
            current["atoms"] = atoms[None].cuda()
            current["features"] = feats[None].cuda()
            return ids.long()
        tts.tokens = custom_tokens
        for voice_label, voice_path in voices:
            voice = tts.voice_latents(str(voice_path))
            for row in rows:
                current["language"] = row["language"]
                for seed in (11,):
                    started = time.time()
                    wave = tts.generate([(row["ipa"], voice)], seed=seed)[0]
                    name = f"{arm}_{voice_label}_{row['filename']}_s{seed}.wav"
                    sf.write(wav_root / name, np.asarray(wave, dtype="float32"), 24_000)
                    records.append({"arm": arm, "voice": voice_label, "voice_sha256": sha256(voice_path),
                                    "row": row["filename"], "language": row["language"], "text": row["ipa"],
                                    "seed": seed, "file": f"wav/{name}", "duration_s": len(wave) / 24000,
                                    "elapsed_s": time.time() - started})
        del tts
        torch.cuda.empty_cache()
    result = {"status": "COMPLETE", "experiment": "B25-interface-free-running-heldout",
              "model_sha256": sha256(args.model_dir / "model.safetensors"),
              "training_result": str(args.training_result), "training_result_sha256": sha256(args.training_result),
              "guided": {"cfg": 1.0, "temperature": 0.3, "eos_threshold": -4.0, "eos_countdown": 1},
              "rows": len(rows), "voices": [x[0] for x in voices], "records": records,
              "interpretation": "Paired free-running held-out audio artifact; independent realization, preservation and listening audits remain required."}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps({"status": result["status"], "records": len(records), "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
