#!/usr/bin/env python3
"""Free-running guided evaluation of Contextual Phonetic Encoder (CPE) arms vs Unigram teacher.

Evaluates on held-out test rows (seen & held-out compositional segments, with independent
same-speaker prompts) under the exact guided serving defaults (`cfg=2.0, temp=0.3,
eos_threshold=-1.0, eos_countdown=1, voice_sec=5.0`), comparing:
  - `teacher_unigram` : immutable Mixed23 with original Unigram tokenizer
  - `cpe_true_lang`   : trained CPE arm with true language FiLM
  - `cpe_null_lang`   : trained CPE arm with `language=None` (zero-shot mode!)
  - `cpe_wrong_lang`  : trained CPE arm with mismatched language FiLM (language-channel test)

Records WAVs, active duration, EOS cap rate, exact prefix-encoder latency (`cpe_prefill_ms`),
decode latency (`decode_ms`), and token-length ratio (`segment_length / unigram_length`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import safetensors.torch
import soundfile as sf
import torch

from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder
from neon_cpe.serving_bridge import generate_with_cpe


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True, help="trained Package 2 run directory")
    ap.add_argument("--manifest", type=Path, required=True, help="held-out test manifest JSONL")
    ap.add_argument("--path-map", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--seed", type=int, action="append", default=None)
    ap.add_argument("--n-bins", type=int, default=4006)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--eos-threshold", type=float, default=-1.0)
    ap.add_argument("--eos-countdown", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=375)
    ap.add_argument("--voice-sec", type=float, default=5.0)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    seeds = args.seed or [11, 29, 47]
    path_map = [tuple(x.split("=", 1)) for x in args.path_map]

    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes import batch as serving

    run_meta = json.loads((args.run_dir / "results.json").read_text(encoding="utf-8"))
    cpe_cfg = CPEConfig.from_json(json.loads((args.run_dir / "cpe_config.json").read_text(encoding="utf-8")))
    state = safetensors.torch.load_file(str(args.run_dir / "cpe_checkpoint.safetensors"))
    cpe = ContextualPhoneticEncoder.from_export(cpe_cfg, state).to(args.device).eval()

    # Load test rows & assign independent same-speaker prompts
    raw = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for old, new in path_map:
            if str(r["audio"]).startswith(old):
                r["audio"] = new + str(r["audio"])[len(old) :]
                break
        raw.append(r)
        if args.limit and len(raw) >= args.limit:
            break
    by_spk: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in raw:
        by_spk[(str(r["language"]), str(r["speaker"]))].append(r)
    rows = []
    for r in raw:
        mates = sorted((m for m in by_spk[(str(r["language"]), str(r["speaker"]))] if m["filename"] != r["filename"]),
                       key=lambda m: m["filename"])
        if mates:
            pick = mates[random.Random(f"eval:{r['filename']}").randrange(len(mates))]
            rows.append({**r, "prompt_audio": pick["audio"], "prompt_filename": pick["filename"]})
    if not rows:
        raise RuntimeError("no test rows have an independent same-speaker prompt")

    # Build base teacher and student (with any optionally thawed transformer layers installed)
    def _load_tts(install_layers: bool):
        tts = serving.PhonemeBatchTTS.load(
            args.model_dir,
            device=args.device,
            tokenizer=str(args.model_dir / "tokenizer.json"),
            n_bins=args.n_bins,
            temp=args.temp,
            cfg=args.cfg,
            eos_threshold=args.eos_threshold,
            eos_countdown=args.eos_countdown,
            n_steps=1,
            max_frames=args.max_frames,
            voice_sec=args.voice_sec,
        )
        if install_layers:
            own = tts.flow.transformer.state_dict()
            with torch.no_grad():
                for k, v in state.items():
                    if k.startswith("transformer."):
                        sub = k.removeprefix("transformer.")
                        own[sub].copy_(v.to(own[sub].device, own[sub].dtype))
        return tts

    tts_base = _load_tts(install_layers=False)
    tts_student = _load_tts(install_layers=True)

    args.out.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out / "wav"
    wav_dir.mkdir(exist_ok=True)

    records = []
    started = time.time()
    all_langs = list(cpe_cfg.languages)

    for row in rows:
        v_lat = tts_base.voice_latents(str(row["prompt_audio"]))
        unigram_len = int(tts_base.tokens(row["ipa"]).numel())
        others = [lg for lg in all_langs if lg != row["language"]]
        wrong_lang = others[0] if others else None

        for seed in seeds:
            # 1. Teacher Unigram baseline
            t0 = time.time()
            w_base = tts_base.generate([(row["ipa"], v_lat)], seed=int(seed))[0]
            f_base = int(round(len(w_base) / tts_base.samples_per_frame))
            rel_b = f"wav/teacher_unigram__{row['filename']}__s{seed}.wav"
            sf.write(args.out / rel_b, np.asarray(w_base, dtype="float32"), tts_base.sr)
            records.append({
                "condition": "teacher_unigram",
                "filename": row["filename"],
                "language": row["language"],
                "speaker": str(row["speaker"]),
                "ipa": row["ipa"],
                "seed": int(seed),
                "wav_file": rel_b,
                "token_length": unigram_len,
                "frames": f_base,
                "duration_s": float(len(w_base) / tts_base.sr),
                "hit_max_frames": f_base >= tts_base.max_frames,
                "cpe_prefill_ms": 0.0,
                "elapsed_s": float(time.time() - t0),
            })

            # 2. CPE conditions: true_lang, null_lang (zero-shot), wrong_lang
            conds = [("cpe_true_lang", row["language"]), ("cpe_null_lang", None)]
            if wrong_lang is not None and cpe.lang_film is not None:
                conds.append(("cpe_wrong_lang", wrong_lang))
            for cname, lg in conds:
                t0 = time.time()
                out = generate_with_cpe(
                    tts_student.flow,
                    cpe,
                    row["ipa"],
                    v_lat,
                    language=lg,
                    mimi=tts_student.mimi,
                    cfg=args.cfg,
                    temp=args.temp,
                    eos_threshold=args.eos_threshold,
                    eos_countdown=args.eos_countdown,
                    max_frames=args.max_frames,
                    seed=int(seed),
                )
                wav = out["waveform"]
                assert wav is not None
                rel = f"wav/{cname}__{row['filename']}__s{seed}.wav"
                sf.write(args.out / rel, np.asarray(wav, dtype="float32"), tts_student.sr)
                records.append({
                    "condition": cname,
                    "filename": row["filename"],
                    "language": row["language"],
                    "requested_lang": lg,
                    "speaker": str(row["speaker"]),
                    "ipa": row["ipa"],
                    "seed": int(seed),
                    "wav_file": rel,
                    "token_length": out["segment_length"],
                    "length_ratio_vs_unigram": float(out["segment_length"] / max(unigram_len, 1)),
                    "frames": out["frames"],
                    "duration_s": float(len(wav) / tts_student.sr),
                    "hit_max_frames": out["hit_max_frames"],
                    "cpe_prefill_ms": out["cpe_prefill_ms"],
                    "decode_ms": out["decode_ms"],
                    "elapsed_s": float(time.time() - t0),
                })

    summary = {}
    for cond in sorted({r["condition"] for r in records}):
        sub = [r for r in records if r["condition"] == cond]
        summary[cond] = {
            "n_records": len(sub),
            "median_duration_s": float(np.median([r["duration_s"] for r in sub])),
            "cap_rate": float(np.mean([r["hit_max_frames"] for r in sub])),
            "median_cpe_prefill_ms": float(np.median([r["cpe_prefill_ms"] for r in sub])),
            "median_token_length": float(np.median([r["token_length"] for r in sub])),
        }

    result = {
        "status": "COMPLETE",
        "experiment": "neon_exp2_cpe_free_running_eval",
        "arm": cpe_cfg.arm,
        "run_dir": str(args.run_dir.resolve()),
        "base_model_sha256": sha256(args.model_dir / "model.safetensors"),
        "serving_defaults": dict(serving.DEFAULTS),
        "effective_config": {"cfg": args.cfg, "temp": args.temp, "eos_threshold": args.eos_threshold,
                             "eos_countdown": args.eos_countdown, "max_frames": args.max_frames, "voice_sec": args.voice_sec},
        "cpe_parameters": cpe.count_parameters(),
        "train_layers": run_meta.get("train_layers", []),
        "summary": summary,
        "elapsed_s": float(time.time() - started),
        "records": records,
    }
    (args.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "arm": cpe_cfg.arm, "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
