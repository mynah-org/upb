#!/usr/bin/env python3
"""Read-only Agent A preflight for Neon Exp1 and the shared Fable P3 gate.

This loads the real Pocket checkpoint on the requested device (CPU by default),
checks the exact serving defaults and voice inputs, and compares Neon gamma=0
latents with the canonical PhonemeBatchTTS.latents path.  It deliberately does
not run Fable P3 generation: that sampler is the complementary implementation
and would duplicate Neon CFG work after the shared parity gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import soundfile as sf
import torch


HERE = Path(__file__).resolve().parents[1]
NEON = HERE / "neon_exp1"
sys.path.insert(0, str(NEON))

from neon_upb.contrastive_cfg import generate_contrastive_rollout  # noqa: E402
from neon_upb.pairs import load_cases  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True)
    ap.add_argument("--voice", type=Path, action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    ap.add_argument("--case-id", default="es_perro_kore")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-frames", type=int, default=375)
    ap.add_argument("--parity-tol", type=float, default=1e-5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if len(args.voice) < 2:
        raise ValueError("provide both required voice paths for the DGX1 gate")
    required = [args.model_dir / x for x in ("model.yaml", "model.safetensors", "tokenizer.json")]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("missing checkpoint files: " + ", ".join(missing))

    voices = []
    for label, raw in args.voice:
        path = Path(raw).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        info = sf.info(str(path))
        if info.frames < 1 or info.samplerate < 1:
            raise ValueError(f"invalid voice audio: {path}")
        voices.append({"label": label, "path": str(path), "sha256": sha256(path),
                       "samplerate": info.samplerate, "channels": info.channels,
                       "duration_s": info.duration})

    cases = load_cases(contrasts=["es_rhotic"], splits=["train", "heldout"])
    case = next((c for c in cases if c.case_id == args.case_id), None)
    if case is None or " " not in case.pos_ipa or " " not in case.neg_ipa:
        raise ValueError(f"case {args.case_id!r} is not a natural carrier minimal pair")

    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes.batch import PhonemeBatchTTS

    tts = PhonemeBatchTTS.load(
        args.model_dir,
        device=args.device,
        tokenizer=str(args.model_dir / "tokenizer.json"),
        n_bins=4006,
        temp=0.3,
        cfg=2.0,
        eos_threshold=-1.0,
        eos_countdown=1,
        n_steps=1,
        max_frames=args.max_frames,
        voice_sec=5.0,
    )
    defaults = {k: getattr(tts, k) for k in
                ("temp", "cfg", "eos_threshold", "eos_countdown", "n_steps", "max_frames", "voice_sec")}
    expected = {"temp": 0.3, "cfg": 2.0, "eos_threshold": -1.0,
                "eos_countdown": 1, "n_steps": 1, "max_frames": args.max_frames,
                "voice_sec": 5.0}
    if defaults != expected:
        raise RuntimeError(f"decoder settings changed: {defaults} != {expected}")
    if not getattr(tts.flow, "insert_bos_before_voice", False):
        raise RuntimeError("Pocket FlowLM lacks insert_bos_before_voice")
    if getattr(tts.flow.conditioner, "embed", None).num_embeddings - 1 != 4006:
        raise RuntimeError("checkpoint/tokenizer n_bins contract is not 4006")

    parity = []
    for voice in voices:
        voice_latents = tts.voice_latents(voice["path"])
        pos_tokens = tts.tokens(case.pos_ipa)
        neg_tokens = tts.tokens(case.neg_ipa)
        stock = tts.latents([(case.pos_ipa, voice_latents)], seed=args.seed)[0]
        roll = generate_contrastive_rollout(
            tts.flow, pos_tokens, neg_tokens, voice_latents,
            cfg=tts.cfg, gamma=0.0, temp=tts.temp,
            eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown,
            n_steps=tts.n_steps, max_frames=tts.max_frames, seed=args.seed,
        )
        n = min(len(stock), roll.latents_raw.shape[0])
        max_abs = float((stock[:n].float() - roll.latents_raw[:n].float()).abs().max()) if n else 0.0
        item = {"voice": voice["label"], "stock_frames": len(stock),
                "neon_frames": roll.frames, "max_abs_latent_diff": max_abs,
                "same_length": len(stock) == roll.frames,
                "status": "PASS" if len(stock) == roll.frames and max_abs <= args.parity_tol else "FAIL"}
        parity.append(item)
        if item["status"] != "PASS":
            raise RuntimeError(f"gamma=0 parity failed: {item}")

    result = {"status": "PASS", "scope": "agentA_neon_fable", "neon": "Exp1",
              "fable_p3": "complementary-only; not run", "case": case.to_json(),
              "checkpoint": {p.name: sha256(p) for p in required},
              "voices": voices, "decoder": defaults, "gamma0_parity": parity}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
