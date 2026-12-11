#!/usr/bin/env python3
"""Part 1A — Zero-Training Contrastive / Negative Phonetic CFG Accessibility Oracle.

Runs the synchronized 3-branch Contrastive CFG sampler `[pos, neg, uncond]` on
natural carrier minimal pairs under the true guided serving regime (`cfg=2.0`,
`temp=0.3`, `eos_threshold=-1.0`, `eos_countdown=1`, `voice_sec=5.0`) across:
  - gamma = 0.0                (exact stock guided parity reference)
  - gamma > 0 (e.g. +0.5,+1.0) (amplify pos away from neg twin)
  - gamma < 0 (e.g. -0.75)     (directional reversal control toward neg twin)
  - control = random_dir       (norm-matched orthogonal random vector control)
  - relabel control            (optional cross-language spelling e.g. pˈerːo at gamma=0)

Saves WAVs, raw Mimi latents (`.pt`) + `z_diff_norm` localization profiles (used
directly by Part 1B without lossy re-encoding), and independent class-blind DSP
+ outer-carrier preservation metrics with paired unit-level bootstrap CIs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch

from neon_upb.acoustic_eval import (
    active_duration_metrics,
    evaluate_acoustic_cue,
    localize_peak_seconds,
    outer_carrier_preservation,
    paired_unit_bootstrap,
)
from neon_upb.contrastive_cfg import generate_contrastive_rollout
from neon_upb.pairs import load_cases


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json_default(value):
    """Serialize path metadata without changing the experiment payload."""
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True)
    ap.add_argument("--voice", type=Path, action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases-jsonl", type=Path, default=None, help="optional custom minimal-pair JSONL")
    ap.add_argument("--contrasts", default="es_rhotic,cs_r_caron,it_gemination,stop_voicing")
    ap.add_argument("--splits", default="train,heldout")
    ap.add_argument("--gammas", default="-0.75,0.0,0.5,1.0,1.5")
    ap.add_argument("--random-dir-gamma", type=float, default=1.0)
    ap.add_argument("--gate-mode", choices=("none", "soft_relative", "hard_relative"), default="none")
    ap.add_argument("--gate-tau", type=float, default=0.20)
    ap.add_argument("--eos-source", choices=("pos_cfg", "contrastive"), default="pos_cfg")
    ap.add_argument("--include-relabel", action="store_true", default=True)
    ap.add_argument("--seed", type=int, action="append", default=None)
    ap.add_argument("--n-bins", type=int, default=4006)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--eos-threshold", type=float, default=-1.0)
    ap.add_argument("--eos-countdown", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=375)
    ap.add_argument("--voice-sec", type=float, default=5.0)
    ap.add_argument("--save-latents", action="store_true", default=True)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    seeds = args.seed or [11, 29, 47, 73]
    gammas = [float(x) for x in args.gammas.split(",") if x.strip()]
    if 0.0 not in gammas:
        gammas = [0.0] + gammas
    contrasts = [x.strip() for x in args.contrasts.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    cases = load_cases(args.cases_jsonl, contrasts=contrasts, splits=splits)

    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes.batch import DEFAULTS, PhonemeBatchTTS

    args.out.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out / "wav"
    lat_dir = args.out / "latents"
    wav_dir.mkdir(exist_ok=True)
    if args.save_latents:
        lat_dir.mkdir(exist_ok=True)

    tts = PhonemeBatchTTS.load(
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

    voices = [(label, Path(path).resolve()) for label, path in args.voice]
    for _, vp in voices:
        if not vp.is_file():
            raise FileNotFoundError(vp)

    # Conditions per (voice, case, seed):
    #   ("base_pos", gamma=0.0, "none", pos_ipa, neg_ipa)
    #   ("base_neg", gamma=0.0, "none", neg_ipa, pos_ipa)  <- paired twin baseline!
    #   ("ccfg_g{g}", gamma=g, "none", pos_ipa, neg_ipa)   for g != 0
    #   ("random_dir_g{r}", gamma=r, "random_dir", pos_ipa, neg_ipa)
    #   ("relabel", gamma=0.0, "none", relabel_ipa, neg_ipa) if case.relabel_ipa
    records: list[dict] = []
    started = time.time()

    for voice_label, voice_path in voices:
        voice_lat = tts.voice_latents(str(voice_path))
        voice_sha = sha256(voice_path)
        for case in cases:
            pos_tok = tts.tokens(case.pos_ipa)
            neg_tok = tts.tokens(case.neg_ipa)
            rel_tok = tts.tokens(case.relabel_ipa) if (args.include_relabel and case.relabel_ipa) else None

            for seed in seeds:
                # 1. Always run base_pos first so we have the exact reference waveform & localization peak
                ref_rollout = generate_contrastive_rollout(
                    tts.flow,
                    pos_tok,
                    neg_tok,
                    voice_lat,
                    mimi=tts.mimi,
                    cfg=args.cfg,
                    gamma=0.0,
                    temp=args.temp,
                    eos_threshold=args.eos_threshold,
                    eos_countdown=args.eos_countdown,
                    max_frames=args.max_frames,
                    seed=int(seed),
                    gate_mode=args.gate_mode,
                    gate_tau=args.gate_tau,
                    eos_source=args.eos_source,
                    control_mode="none",
                )
                ref_wav = ref_rollout.waveform
                assert ref_wav is not None
                ref_peak_s = localize_peak_seconds(ref_rollout.z_diff_norm, frame_rate=tts.mimi.frame_rate)

                arm_specs = [
                    ("base_pos", 0.0, "none", pos_tok, neg_tok, case.pos_ipa, ref_rollout),
                    ("base_neg", 0.0, "none", neg_tok, pos_tok, case.neg_ipa, None),
                ]
                for g in gammas:
                    if g == 0.0:
                        continue
                    tag = f"ccfg_g{g:+.2f}".replace("+", "p").replace("-", "m").replace(".", "d")
                    arm_specs.append((tag, g, "none", pos_tok, neg_tok, case.pos_ipa, None))
                rtag = f"random_dir_g{args.random_dir_gamma:+.2f}".replace("+", "p").replace("-", "m").replace(".", "d")
                arm_specs.append((rtag, args.random_dir_gamma, "random_dir", pos_tok, neg_tok, case.pos_ipa, None))
                if rel_tok is not None:
                    arm_specs.append(("relabel", 0.0, "none", rel_tok, neg_tok, case.relabel_ipa, None))

                for arm_name, gamma_val, ctrl_mode, p_tok, n_tok, req_ipa, precomputed in arm_specs:
                    t0 = time.time()
                    roll = precomputed if precomputed is not None else generate_contrastive_rollout(
                        tts.flow,
                        p_tok,
                        n_tok,
                        voice_lat,
                        mimi=tts.mimi,
                        cfg=args.cfg,
                        gamma=gamma_val,
                        temp=args.temp,
                        eos_threshold=args.eos_threshold,
                        eos_countdown=args.eos_countdown,
                        max_frames=args.max_frames,
                        seed=int(seed),
                        gate_mode=args.gate_mode,
                        gate_tau=args.gate_tau,
                        eos_source=args.eos_source,
                        control_mode=ctrl_mode,
                    )
                    wav = roll.waveform
                    assert wav is not None
                    stem = f"{voice_label}__{case.case_id}__{arm_name}__s{seed}"
                    wav_rel = f"wav/{stem}.wav"
                    sf.write(args.out / wav_rel, wav, tts.sr)

                    lat_rel = None
                    if args.save_latents:
                        lat_rel = f"latents/{stem}.pt"
                        torch.save(
                            {
                                "latents_raw": roll.latents_raw,
                                "voice_latents": voice_lat.detach().cpu(),
                                "pos_tokens": p_tok.detach().cpu(),
                                "neg_tokens": n_tok.detach().cpu(),
                                "z_diff_norm": roll.z_diff_norm,
                                "z_rel_div": roll.z_rel_div,
                                "case_id": case.case_id,
                                "arm": arm_name,
                                "voice": voice_label,
                                "seed": int(seed),
                            },
                            args.out / lat_rel,
                        )

                    peak_s = localize_peak_seconds(roll.z_diff_norm, frame_rate=tts.mimi.frame_rate) or ref_peak_s
                    cue = evaluate_acoustic_cue(case.acoustic_metric, wav, sr=tts.sr, center_s=peak_s)
                    dur = active_duration_metrics(wav, sr=tts.sr)
                    pres = outer_carrier_preservation(wav, ref_wav, sr=tts.sr, target_center_s=ref_peak_s)

                    records.append(
                        {
                            "voice": voice_label,
                            "voice_sha256": voice_sha,
                            "case_id": case.case_id,
                            "contrast": case.contrast,
                            "language": case.language,
                            "split": case.split,
                            "context_cell": case.context_cell,
                            "acoustic_metric": case.acoustic_metric,
                            "arm": arm_name,
                            "gamma": float(gamma_val),
                            "control_mode": ctrl_mode,
                            "requested_ipa": req_ipa,
                            "seed": int(seed),
                            "wav_file": wav_rel,
                            "latent_file": lat_rel,
                            "frames": roll.frames,
                            "hit_max_frames": roll.hit_max_frames,
                            "z_diff_peak_s": peak_s,
                            "z_diff_max": float(max(roll.z_diff_norm)) if roll.z_diff_norm else 0.0,
                            "z_rel_div_max": float(max(roll.z_rel_div)) if roll.z_rel_div else 0.0,
                            "cue": cue,
                            "duration": dur,
                            "preservation": pres,
                            "elapsed_s": float(time.time() - t0),
                        }
                    )

    # Aggregate paired deltas vs base_pos grouped by independent (case_id, voice) unit
    by_contrast_arm: dict[tuple[str, str], dict[tuple[str, str], list[float]]] = defaultdict(lambda: defaultdict(list))
    base_lookup = {(r["voice"], r["case_id"], r["seed"]): r for r in records if r["arm"] == "base_pos"}
    for r in records:
        if r["arm"] == "base_pos":
            continue
        base = base_lookup[(r["voice"], r["case_id"], r["seed"])]
        delta = float(r["cue"]["score"]) - float(base["cue"]["score"])
        by_contrast_arm[(r["contrast"], r["arm"])][(r["case_id"], r["voice"])].append(delta)

    summary: dict[str, dict] = {}
    for (contrast, arm), units in sorted(by_contrast_arm.items()):
        unit_means = [float(np.mean(vs)) for vs in units.values()]
        arm_recs = [r for r in records if r["contrast"] == contrast and r["arm"] == arm]
        summary.setdefault(contrast, {})[arm] = {
            "cue_delta_vs_base_pos": paired_unit_bootstrap(unit_means),
            "median_outer_mel_cos": float(np.median([r["preservation"]["outer_mel_cos"] for r in arm_recs])),
            "median_locality_ratio": float(np.median([r["preservation"]["locality_ratio"] for r in arm_recs])),
            "cap_rate": float(np.mean([r["hit_max_frames"] for r in arm_recs])),
            "median_duration_s": float(np.median([r["duration"]["total_s"] for r in arm_recs])),
            "n_records": len(arm_recs),
        }

    result = {
        "status": "COMPLETE",
        "experiment": "neon_exp1a_contrastive_cfg_oracle",
        "model_sha256": sha256(args.model_dir / "model.safetensors"),
        "tokenizer_sha256": sha256(args.model_dir / "tokenizer.json"),
        "serving_defaults": dict(DEFAULTS),
        "effective_config": {
            "cfg": args.cfg,
            "temp": args.temp,
            "eos_threshold": args.eos_threshold,
            "eos_countdown": args.eos_countdown,
            "max_frames": args.max_frames,
            "voice_sec": args.voice_sec,
            "gate_mode": args.gate_mode,
            "gate_tau": args.gate_tau,
            "eos_source": args.eos_source,
            "gammas": gammas,
            "random_dir_gamma": args.random_dir_gamma,
        },
        "seeds": seeds,
        "voices": [{"label": lbl, "path": str(vp), "sha256": sha256(vp)} for lbl, vp in voices],
        "n_cases": len(cases),
        "n_records": len(records),
        "elapsed_s": float(time.time() - started),
        "summary_by_contrast": summary,
        "records": records,
    }
    (args.out / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "COMPLETE", "n_records": len(records), "summary_by_contrast": summary}, indent=2,
                     default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
