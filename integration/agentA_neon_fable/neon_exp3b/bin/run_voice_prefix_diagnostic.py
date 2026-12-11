#!/usr/bin/env python3
"""Package 3B-1 — Inference-Only Voice-Prefix Disentanglement Diagnostic.

Tests BEFORE any resampler training whether temporal scrambling of `voice_latents`
(`block_permuted_k2`, `block_permuted_k4`, `reversed`) preserves speaker identity
while reducing cross-lingual accent hijack and short-utterance prompt copying.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

EXP3B_ROOT = Path(__file__).resolve().parents[1]
EXP1_ROOT = EXP3B_ROOT.parent / "exp1_contrastive_cfg_and_onpolicy"
sys.path.insert(0, str(EXP3B_ROOT))
sys.path.insert(0, str(EXP1_ROOT))

import numpy as np
import soundfile as sf

from neon_upb.acoustic_eval import active_duration_metrics, evaluate_acoustic_cue, log_mel_features
from neon_upb.json_io import write_json_strict
from neon_upb.pairs import load_cases
from neon_vpd.prompt_transforms import prompt_copying_score, speaker_and_prosody_metrics, transform_voice_latents

MODES = ("natural", "block_permuted_k2", "block_permuted_k4", "reversed")
SHORT_COPY_PROBES = [
    {"case_id": "short_es_perro", "language": "es", "ipa": "el ˈpero", "contrast": "short_copy", "acoustic_metric": "trill_modulation"},
    {"case_id": "short_it_fatto", "language": "it", "ipa": "il ˈfatːo", "contrast": "short_copy", "acoustic_metric": "duration_ratio"},
    {"case_id": "short_cs_reka", "language": "cs", "ipa": "ta ˈr̝ɛka", "contrast": "short_copy", "acoustic_metric": "r_caron_centroid"},
]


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
    ap.add_argument("--voice", type=str, action="append", nargs=3, metavar=("LABEL", "LANG", "PATH"), required=True,
                    help="voice prompt tuple: LABEL LANGUAGE PATH (include both native & cross-lingual voices)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-cases", type=int, default=6)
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
    cases = load_cases(contrasts=["es_rhotic", "cs_r_caron", "it_gemination"])[: args.max_cases]

    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes.batch import DEFAULTS, PhonemeBatchTTS
    try:
        from hybrid.tts.phonemes.prompt_window import conditioning_window
    except ModuleNotFoundError:
        # The UPB phoneme root on the workers predates prompt_window.py. This is its mode="off" path,
        # i.e. exactly the window PhonemeBatchTTS.voice_latents encodes (same reader, resampler, cut).
        def conditioning_window(path: str, out_sr: int, voice_sec: float, mode: str = "off"):
            import torch
            from pocket_tts.data.audio import audio_read
            from pocket_tts.data.audio_utils import convert_audio
            if mode != "off":
                raise ValueError("prompt-level modes need hybrid.tts.phonemes.prompt_window")
            try:
                wav, sr = audio_read(path)
            except Exception:  # pocket-tts reads 16-bit PCM WAV only
                x, sr = sf.read(str(path), dtype="float32", always_2d=True)
                wav = torch.from_numpy(x.T.copy())
            wav = wav.mean(0, keepdim=True) if wav.dim() == 2 else wav[None]
            return convert_audio(wav, sr, out_sr, 1)[..., : int(voice_sec * out_sr)], None

    args.out.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out / "wav"
    wav_dir.mkdir(exist_ok=True)

    tts = PhonemeBatchTTS.load(
        args.model_dir, device=args.device, tokenizer=str(args.model_dir / "tokenizer.json"),
        n_bins=args.n_bins, temp=args.temp, cfg=args.cfg, eos_threshold=args.eos_threshold,
        eos_countdown=args.eos_countdown, n_steps=1, max_frames=args.max_frames, voice_sec=args.voice_sec,
    )

    voices = [(str(lbl), str(lg), Path(vp).resolve()) for lbl, lg, vp in args.voice]
    for _, _, vp in voices:
        if not vp.is_file():
            raise FileNotFoundError(vp)

    utterances = [
        {"case_id": c.case_id, "language": c.language, "ipa": c.pos_ipa, "contrast": c.contrast, "acoustic_metric": c.acoustic_metric}
        for c in cases
    ] + SHORT_COPY_PROBES

    records: list[dict] = []
    started = time.time()

    for v_lbl, v_lang, v_path in voices:
        raw_lat = tts.voice_latents(str(v_path))
        pwav_t, _ = conditioning_window(str(v_path), tts.sr, args.voice_sec, "off")
        prompt_wav = pwav_t.reshape(-1).numpy()
        v_sha = sha256(v_path)

        for utt in utterances:
            lang_match = "same_lang" if v_lang == utt["language"] else "cross_lang"
            for mode in MODES:
                for seed in seeds:
                    v_mod = transform_voice_latents(raw_lat, mode, seed=int(seed) + 17)
                    t0 = time.time()
                    wav = tts.generate([(utt["ipa"], v_mod)], seed=int(seed))[0]
                    frames = int(round(len(wav) / tts.samples_per_frame))
                    stem = f"{v_lbl}__{lang_match}__{utt['case_id']}__{mode}__s{seed}"
                    rel = f"wav/{stem}.wav"
                    sf.write(args.out / rel, np.asarray(wav, dtype="float32"), tts.sr)

                    cue = evaluate_acoustic_cue(utt["acoustic_metric"], wav, sr=tts.sr, center_s=None)
                    dur = active_duration_metrics(wav, sr=tts.sr)
                    spk = speaker_and_prosody_metrics(wav, prompt_wav, sr=tts.sr, log_mel_fn=log_mel_features)
                    copy_sim = prompt_copying_score(wav, prompt_wav, sr=tts.sr, log_mel_fn=log_mel_features)
                    records.append({
                        "voice": v_lbl, "voice_lang": v_lang, "voice_sha256": v_sha,
                        "lang_match": lang_match, "case_id": utt["case_id"], "language": utt["language"],
                        "contrast": utt["contrast"], "ipa": utt["ipa"], "mode": mode, "seed": int(seed),
                        "wav_file": rel, "frames": frames, "hit_max_frames": frames >= tts.max_frames,
                        "cue": cue, "duration": dur, "speaker_prosody": spk, "prompt_copy_cos": copy_sim,
                        "elapsed_s": float(time.time() - t0),
                    })

    summary: dict[str, dict] = {}
    groups = defaultdict(list)
    for r in records:
        groups[(r["lang_match"], r["mode"])].append(r)
    for (lm, mode), sub in sorted(groups.items()):
        summary.setdefault(lm, {})[mode] = {
            "n_records": len(sub),
            "median_speaker_env_cos": float(np.median([r["speaker_prosody"]["speaker_env_cos"] for r in sub])),
            "median_abs_f0_st_diff": float(np.median([abs(r["speaker_prosody"]["f0_semitone_diff"]) for r in sub])),
            "median_prompt_copy_cos": float(np.median([r["prompt_copy_cos"] for r in sub])),
            "median_cue_score": float(np.median([r["cue"]["score"] for r in sub])),
            "median_duration_s": float(np.median([r["duration"]["total_s"] for r in sub])),
            "cap_rate": float(np.mean([r["hit_max_frames"] for r in sub])),
        }

    result = {
        "status": "COMPLETE",
        "experiment": "neon_exp3b_voice_prefix_disentanglement_diagnostic",
        "model_sha256": sha256(args.model_dir / "model.safetensors"),
        "serving_defaults": dict(DEFAULTS),
        "modes": list(MODES),
        "voices": [{"label": lbl, "lang": lg, "path": str(vp), "sha256": sha256(vp)} for lbl, lg, vp in voices],
        "seeds": seeds,
        "n_records": len(records),
        "elapsed_s": float(time.time() - started),
        "summary_by_lang_match_and_mode": summary,
        "records": records,
    }
    write_json_strict(args.out / "results.json", result)
    print(json.dumps({"status": "COMPLETE", "n_records": len(records), "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
