#!/usr/bin/env python3
"""Held-out free-running evaluation of Part 1B checkpoints via stock PhonemeBatchTTS.

Crucially, evaluation runs standard 2-branch guided `PhonemeBatchTTS` (gamma = 0,
NO negative twin, ZERO extra runtime cost) on `split == "heldout"` minimal-pair
carriers and unseen speakers, comparing the base Mixed23 model against each trained
arm (`replay_only`, `random_rollout_control`, `selected_sft`, `flow_dpo`).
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
import safetensors.torch
import soundfile as sf
import torch

from neon_upb.acoustic_eval import (
    active_duration_metrics,
    evaluate_acoustic_cue,
    outer_carrier_preservation,
    paired_unit_bootstrap,
)
from neon_upb.lora_merge import LoRAConfig, inject_lora, load_lora_state, merge_and_unload_lora
from neon_upb.pairs import load_cases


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
    ap.add_argument("--arm-dir", type=Path, action="append", nargs=2, metavar=("ARM", "RUN_DIR"), required=True,
                    help="trained Part 1B run directories containing results.json and lora_delta.safetensors")
    ap.add_argument("--voice", type=Path, action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases-jsonl", type=Path, default=None)
    ap.add_argument("--contrasts", default="es_rhotic,cs_r_caron,it_gemination,stop_voicing")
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


def load_arm_tts(serving, args, run_dir: Path | None):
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
    if run_dir is not None:
        meta = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        lc = meta["lora_config"]
        cfg = LoRAConfig(layers=tuple(lc["layers"]), rank=lc["rank"], alpha=lc["alpha"], submodules=tuple(lc["submodules"]))
        inject_lora(tts.flow, cfg)
        load_lora_state(tts.flow, safetensors.torch.load_file(str(run_dir / "lora_delta.safetensors")))
        merge_and_unload_lora(tts.flow)  # verify zero-overhead merged serving!
    return tts


def main() -> int:
    args = parse_args()
    seeds = args.seed or [11, 29, 47, 73]
    contrasts = [x.strip() for x in args.contrasts.split(",") if x.strip()]
    cases = load_cases(args.cases_jsonl, contrasts=contrasts, splits=["heldout"])

    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes import batch as serving

    args.out.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out / "wav"
    wav_dir.mkdir(exist_ok=True)

    arm_list: list[tuple[str, Path | None]] = [("base_mixed23", None)] + [(a, Path(p)) for a, p in args.arm_dir]
    voices = [(lbl, Path(vp).resolve()) for lbl, vp in args.voice]
    ref_wavs: dict[tuple[str, str, int, str], np.ndarray] = {}
    records: list[dict] = []
    started = time.time()

    for arm_name, run_dir in arm_list:
        tts = load_arm_tts(serving, args, run_dir)
        for v_lbl, v_path in voices:
            v_lat = tts.voice_latents(str(v_path))
            for case in cases:
                for polarity, ipa in (("pos", case.pos_ipa), ("neg", case.neg_ipa)):
                    for seed in seeds:
                        t0 = time.time()
                        wav = tts.generate([(ipa, v_lat)], seed=int(seed))[0]
                        frames = int(round(len(wav) / tts.samples_per_frame))
                        rel = f"wav/{arm_name}__{v_lbl}__{case.case_id}__{polarity}__s{seed}.wav"
                        sf.write(args.out / rel, np.asarray(wav, dtype="float32"), tts.sr)
                        if arm_name == "base_mixed23":
                            ref_wavs[(v_lbl, case.case_id, seed, polarity)] = wav
                        ref = ref_wavs[(v_lbl, case.case_id, seed, polarity)]
                        cue = evaluate_acoustic_cue(case.acoustic_metric, wav, sr=tts.sr, center_s=None)
                        dur = active_duration_metrics(wav, sr=tts.sr)
                        pres = outer_carrier_preservation(wav, ref, sr=tts.sr)
                        records.append(
                            {
                                "arm": arm_name,
                                "voice": v_lbl,
                                "case_id": case.case_id,
                                "contrast": case.contrast,
                                "language": case.language,
                                "polarity": polarity,
                                "ipa": ipa,
                                "seed": int(seed),
                                "wav_file": rel,
                                "frames": frames,
                                "hit_max_frames": frames >= tts.max_frames,
                                "cue": cue,
                                "duration": dur,
                                "preservation_vs_base": pres,
                                "elapsed_s": float(time.time() - t0),
                            }
                        )
        del tts
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Compute pos - neg contrast separation per (arm, contrast) grouped by (case_id, voice)
    pos_map = {(r["arm"], r["voice"], r["case_id"], r["seed"]): r for r in records if r["polarity"] == "pos"}
    neg_map = {(r["arm"], r["voice"], r["case_id"], r["seed"]): r for r in records if r["polarity"] == "neg"}
    summary: dict[str, dict] = {}
    for arm_name, _ in arm_list:
        for contrast in contrasts:
            units: dict[tuple[str, str], list[float]] = defaultdict(list)
            arm_recs = []
            for key, pr in pos_map.items():
                if pr["arm"] != arm_name or pr["contrast"] != contrast:
                    continue
                nr = neg_map[key]
                units[(pr["case_id"], pr["voice"])].append(float(pr["cue"]["score"]) - float(nr["cue"]["score"]))
                arm_recs.extend([pr, nr])
            if not units:
                continue
            unit_means = [float(np.mean(vs)) for vs in units.values()]
            summary.setdefault(contrast, {})[arm_name] = {
                "pos_minus_neg_cue": paired_unit_bootstrap(unit_means),
                "median_outer_mel_cos_vs_base": float(np.median([r["preservation_vs_base"]["outer_mel_cos"] for r in arm_recs])),
                "cap_rate": float(np.mean([r["hit_max_frames"] for r in arm_recs])),
                "median_duration_s": float(np.median([r["duration"]["total_s"] for r in arm_recs])),
                "n_records": len(arm_recs),
            }

    out = {
        "status": "COMPLETE",
        "experiment": "neon_exp1b_heldout_free_running_eval",
        "base_model_sha256": sha256(args.model_dir / "model.safetensors"),
        "serving_defaults": dict(serving.DEFAULTS),
        "effective_config": {"cfg": args.cfg, "temp": args.temp, "eos_threshold": args.eos_threshold,
                             "eos_countdown": args.eos_countdown, "max_frames": args.max_frames, "voice_sec": args.voice_sec},
        "seeds": seeds,
        "n_cases": len(cases),
        "n_records": len(records),
        "elapsed_s": float(time.time() - started),
        "summary_by_contrast": summary,
        "records": records,
    }
    (args.out / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "summary_by_contrast": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
