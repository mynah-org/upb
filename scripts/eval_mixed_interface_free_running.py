#!/usr/bin/env python3
"""Free-running retention test for the mixed-segmentation student."""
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

from mixed_segmentation import MixedVocabulary, mixed_ids


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def resolve(path: Path) -> Path:
    if path.exists(): return path
    if path.parent.name.endswith("-LATEST"):
        candidates = sorted(path.parent.parent.glob(path.parent.name[:-7] + "-*/" + path.name))
        if candidates: return candidates[-1]
    raise FileNotFoundError(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True); ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True); ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--training-result", type=Path, required=True); ap.add_argument("--voice", type=Path, action="append", nargs=2, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(); args.out.parent.mkdir(parents=True, exist_ok=True); wav_root = args.out.parent / "wav"; wav_root.mkdir(exist_ok=True)
    result_path = resolve(args.training_result); training = json.loads(result_path.read_text())
    contract = json.loads((result_path.parent / "interface_contract.json").read_text())
    vocabulary = MixedVocabulary(contract["vocabulary"], contract["native_symbols"], int(contract["base_embedding_rows"]))
    state = safetensors.torch.load_file(str(result_path.parent / "mixed_interface.safetensors"), device="cuda")
    rows = [json.loads(x) for x in (args.data_dir / "test.jsonl").read_text().splitlines()[:12]]
    sys.path.insert(0, str(args.phoneme_root)); sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes.batch import PhonemeBatchTTS
    records = []
    for mode in ("unigram", "compact"):
        for label, path in args.voice:
            tts = PhonemeBatchTTS.load(args.model_dir, device="cuda", tokenizer=str(args.model_dir / "tokenizer.json"),
                                       n_bins=4006, temp=0.3, cfg=1.0, eos_threshold=-4.0, eos_countdown=1,
                                       n_steps=1, max_frames=375, voice_sec=5.0)
            if mode == "compact":
                missing_rng = __import__("random").Random(20261219)
                embedding = torch.nn.Embedding(state["conditioner.embed.weight"].shape[0], state["conditioner.embed.weight"].shape[1], padding_idx=0).cuda()
                embedding.weight.data.copy_(state["conditioner.embed.weight"])
                tts.flow.conditioner.embed = embedding
                tts.flow.load_state_dict(state, strict=False)
                def custom_tokens(text: str, _tts=tts):
                    ids, _, _ = mixed_ids(text, _tts.flow.conditioner.tokenizer, vocabulary, missing_rng, 1.0)
                    return torch.tensor(ids, dtype=torch.long)
                tts.tokens = custom_tokens
            voice = tts.voice_latents(str(path))
            for row in rows:
                started = time.time(); wave = tts.generate([(row["ipa"], voice)], seed=11)[0]
                name = f"{mode}_{label}_{row['filename']}.wav"; sf.write(wav_root / name, np.asarray(wave, dtype="float32"), 24000)
                records.append({"mode": mode, "voice": label, "row": row["filename"], "language": row["language"],
                                "text": row["ipa"], "file": f"wav/{name}", "duration_s": len(wave) / 24000,
                                "elapsed_s": time.time() - started})
            del tts; torch.cuda.empty_cache()
    result = {"status": "COMPLETE", "experiment": "B38-mixed-interface-free-running-retention",
              "training_result": str(result_path), "training_result_sha256": sha256(result_path),
              "model_sha256": sha256(args.model_dir / "model.safetensors"), "decoder":{"cfg":1.0,"temperature":0.3,"eos_threshold":-4.0,"eos_countdown":1,"lsd_steps":1},
              "rows": len(rows), "records": records,
              "interpretation": "Compact mixed-segmentation versus unchanged Unigram free-running retention artifact; ASR, acoustic preservation and listening are required before promotion."}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps({"status": result["status"], "records": len(records)}, indent=2))


if __name__ == "__main__": main()
