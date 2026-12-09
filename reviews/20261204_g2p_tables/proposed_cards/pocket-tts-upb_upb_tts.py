#!/usr/bin/env python3
"""Minimal UPB inference: the frozen Mixed23 backbone driven by a UPB phonetic-feature encoder.

Research preview. One utterance, CPU is enough (a few seconds of compute per second of audio).

  python upb_tts.py --backbone MIXED23_DIR --engine-root MYNAH_S2S_DIR --encoder encoders/upb-23 \
      --text "Buongiorno, come stai oggi?" --language it --voice reference.wav --out out.wav
  python upb_tts.py ... --ipa "bʊond͡ʒˈɔrno kˌome stˈaj ˈɔd͡ʒːɪ" --language it --voice reference.wav --out out.wav
  python upb_tts.py ... --baseline          # the same IPA through Mixed23's own tokenizer, for comparison

--backbone     a local download of gabrione/pocket-tts-phonemes-multilang at the revision named in manifest.json
--engine-root  a clone of https://github.com/mynah-org/mynah-s2s (provides the phoneme serving code)
--pocket-root  a clone of https://github.com/kyutai-labs/pocket-tts, only if `pocket_tts` is not installed
Text is converted to IPA word by word with libespeak-ng, the training G2P of the espeak languages only; zu, yo, ha,
lg, rw, xh and sn were trained on rule-table IPA, so pass --ipa for them (made with the backbone revision's tables).
The voice reference should be clean, normally loud, with speech in its first 5 seconds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ESPEAK = {"en": "en-us"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", type=Path, required=True)
    ap.add_argument("--engine-root", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path)
    ap.add_argument("--encoder", type=Path, default=HERE / "encoders" / "upb-23")
    ap.add_argument("--text")
    ap.add_argument("--ipa")
    ap.add_argument("--language", required=True)
    ap.add_argument("--voice", type=Path, required=True)
    ap.add_argument("--baseline", action="store_true", help="use Mixed23's own tokenizer instead of the UPB encoder")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not (args.text or args.ipa):
        ap.error("give --text or --ipa")

    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(args.engine_root))
    if args.pocket_root:
        sys.path.insert(0, str(args.pocket_root))
    import numpy as np
    import safetensors.torch
    import soundfile as sf
    import torch
    from hybrid.tts.phonemes import batch as serving
    from upb_encoder.encoder import CPEConfig, ContextualPhoneticEncoder
    from upb_encoder.serving_bridge import generate_with_cpe

    torch.set_grad_enabled(False)
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8")) if (HERE / "manifest.json").exists() else {}
    want = (manifest.get("backbone") or {}).get("model_safetensors_sha256")
    if want:
        h = hashlib.sha256()
        with open(args.backbone / "model.safetensors", "rb") as f:
            for block in iter(lambda: f.read(1 << 22), b""):
                h.update(block)
        if h.hexdigest() != want:
            sys.exit(f"backbone mismatch: model.safetensors is {h.hexdigest()[:12]}, the encoders were trained on {want[:12]}")

    ipa = args.ipa
    if not ipa:
        import g2p_espeak
        g2p_espeak.set_voice(ESPEAK.get(args.language, args.language))
        ipa = g2p_espeak.sentence_ipa(args.text)
    tts = serving.PhonemeBatchTTS.load(args.backbone, device=args.device, tokenizer=str(args.backbone / "tokenizer.json"), n_bins=4006)
    voice = tts.voice_latents(str(args.voice))
    if args.baseline:
        wave = tts.generate([(ipa, voice)], seed=args.seed)[0]
    else:
        cfg = CPEConfig.from_json(json.loads((args.encoder / "cpe_config.json").read_text(encoding="utf-8")))
        cpe = ContextualPhoneticEncoder.from_export(cfg, safetensors.torch.load_file(str(args.encoder / "cpe_checkpoint.safetensors")))
        cpe = cpe.to(args.device).eval()
        out = generate_with_cpe(tts.flow, cpe, ipa, voice, language=args.language, mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp,
                                eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown, n_steps=tts.n_steps,
                                max_frames=tts.max_frames, seed=args.seed)
        wave = out["waveform"]
        if out["hit_max_frames"]:
            print("warning: generation reached the frame limit (no end of speech predicted)", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, np.asarray(wave, dtype="float32"), tts.sr)
    print(json.dumps({"out": str(args.out), "ipa": ipa, "language": args.language, "seconds": round(len(wave) / tts.sr, 2),
                      "variant": "mixed23" if args.baseline else "upb", "encoder": None if args.baseline else args.encoder.name},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
