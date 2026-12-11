#!/usr/bin/env python3
"""Package A -- free-running evaluation of one interface checkpoint.

Reads the contract the trainer wrote, rebuilds the table, loads the checkpoint,
and generates audio with the *same* preprocessing used in training.  Then it
records what a free-running comparison must record:

* the number of frames and the stop reason (EOS vs frame limit) per row;
* the paired frame/duration delta against the teacher;
* WAVs, so an independent scorer can be run afterwards;
* an optional intelligibility score through ``--asr-command``.

The teacher is generated through the identical sampler (``TrainableTTS.generate``)
at ``cfg=1`` (the student's decoding regime) and, separately, at the serving
default ``cfg=2`` as the operating-regime reference.  A student is *never*
compared against a teacher run at a different cfg without both being reported.

CER is not implemented here on purpose: the campaign's recognition scorers have
a history of being uncalibrated on generated speech, so this script only *calls*
one and records the command, hash and output.  With no ``--asr-command`` the
result is ``NOT_MEASURED`` and the verdict is INCONCLUSIVE, not PASS.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from upb_lab.data import choose_prompt, read_manifest, remap_paths, sha256_file  # noqa: E402
from upb_lab.model import (build_model, expand_embedding, generate_latents, load_interface,  # noqa: E402
                           teacher_sampler, tokenizer_of)
from upb_lab.sequences import SequenceConfig, sequence_ids, teacher_ids  # noqa: E402
from upb_lab.vocab import SegmentVocabulary, filter_oov  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--pocket-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--contract", required=True, help="interface_contract.json from the trainer")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--control", default="none", choices=["none", "scramble"],
                        help="id control used at training time (eval uses the plain scheme)")
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--temp", type=float, default=0.3)
    parser.add_argument("--eos-threshold", type=float, default=-1.0)
    parser.add_argument("--max-frames", type=int, default=375)
    parser.add_argument("--seeds", default="11,29")
    parser.add_argument("--asr-command", default="",
                        help="template with {wavs} {manifest} {out}; must write JSON with 'cer'")
    parser.add_argument("--prompt", default="independent", choices=["independent", "self"],
                        help="independent: another utterance of the same speaker; self: the "
                             "target's own first seconds (a real deployment condition, but it "
                             "leaks the target text into the prompt, so it is never the default)")
    parser.add_argument("--prompt-seed", type=int, default=20261201)
    parser.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out = Path(args.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    vocab = SegmentVocabulary.load(args.contract)
    config = SequenceConfig(scheme=vocab.scheme, control=args.control)
    mapping = dict(item.split("=", 1) for item in args.path_map)
    pool = read_manifest(args.manifest)
    remap_paths(pool, mapping)
    rows = pool[: args.rows]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    model, mimi, _config, teacher = build_model(args.model_dir, args.pocket_root,
                                                device=args.device)
    tokenizer = tokenizer_of(teacher)
    if int(model.flow_lm.conditioner.embed.num_embeddings) - 1 != vocab.base_size:
        raise SystemExit("the checkpoint's tokenizer does not match the contract's base_size")
    expand_embedding(model, vocab)
    applied = load_interface(model, args.checkpoint)
    model.eval()
    sampler_teacher = teacher_sampler(model)

    kept, dropped = filter_oov([row["ipa"] for row in rows], vocab)
    kept_set = set(kept)
    rows = [row for row in rows if row["ipa"] in kept_set]
    if not rows:
        print(json.dumps({"status": "INVALID_IMPLEMENTATION", "why": "no evaluable rows"}))
        return 2

    import random

    from upb_lab.data import load_audio
    from upb_lab.model import encode_audio

    records = []
    for index, row in enumerate(rows):
        if args.prompt == "self":
            prompt_path = Path(row["audio"])
        else:
            import random as _random
            choice = choose_prompt(row, pool, _random.Random(args.prompt_seed * 1_000_003 + index))
            if choice is None:
                continue  # no legitimate prompt: the row is not evaluable, and is counted
            prompt_path = Path(choice["audio"])
        # ``load_audio`` returns CPU tensors while Mimi is loaded on CUDA.
        # Move the prompt before stateful encoding; otherwise the first
        # convolutional state concatenation fails with a device mismatch.
        prompt_audio = load_audio(prompt_path, 24000, 5.0, reject_long=False).to(args.device)
        voice = encode_audio(mimi, prompt_audio)[0]
        student_ids = sequence_ids(row["ipa"], config, vocab, tokenizer, random.Random(index))
        piece_ids = teacher_ids(row["ipa"], tokenizer)
        for seed in seeds:
            # The student is generated in BOTH regimes: cfg=2 is what serving uses, and the
            # unconditional branch (bos_before_voice only) never reads the text table, so the
            # expanded table is no obstacle. Each student arm is paired with the teacher at the
            # same cfg; a cfg=1 student against a cfg=2 teacher confounds interface and guidance.
            for arm, ids, cfg_coef in (("student", student_ids, 1.0),
                                       ("student_cfg2", student_ids, 2.0),
                                       ("teacher_cfg1", piece_ids, 1.0),
                                       ("teacher_cfg2", piece_ids, 2.0)):
                latents = generate_latents(
                    model if arm.startswith("student") else sampler_teacher, [ids],
                    [voice.to(args.device)], max_frames=args.max_frames, temp=args.temp,
                    cfg_coef=cfg_coef, eos_threshold=args.eos_threshold, seed=seed,
                    device=args.device)[0]
                frames = int(latents.shape[0])
                audio = _decode(mimi, latents, args.device)
                name = f"{Path(row['audio']).stem}_{arm}_s{seed}.wav"
                sf.write(str(out / "wav" / name), audio, 24000, subtype="PCM_16")
                records.append({
                    "key": f"{row['speaker']}/{Path(row['audio']).name}", "speaker": row["speaker"],
                    "language": row["language"], "ipa": row["ipa"], "arm": arm, "seed": seed,
                    "cfg": cfg_coef, "frames": frames,
                    "seconds": frames / 12.5, "max_frames_hit": frames >= args.max_frames - 1,
                    "audio_seconds": len(audio) / 24000.0, "wav": name,
                    "tokens": len(ids),
                })

    summary = summarise(records)
    asr = run_asr(args.asr_command, out, records) if args.asr_command else {"status": "NOT_MEASURED"}
    verdict, reasons = classify(summary, asr)
    result = {
        "status": "COMPLETE",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(Path(args.checkpoint)),
        "contract": str(args.contract),
        "contract_digest": vocab.digest(),
        "loaded_tensors": sorted(applied),
        "ids_at_eval": "plain scheme (deployment condition); the matched-gap comparison lives in "
                       "train_interface.py",
        "decoding": {"temp": args.temp, "eos_threshold": args.eos_threshold,
                     "max_frames": args.max_frames, "seeds": seeds, "n_steps": 1,
                     "arms": {"student": 1.0, "student_cfg2": 2.0, "teacher_cfg1": 1.0, "teacher_cfg2": 2.0},
                     "matched_pairs": [list(p) for p in MATCHED_PAIRS]},
        "rows": len(rows), "rows_evaluated": len({r["key"] for r in records}),
        "heldout_oov": {"dropped": len(dropped), "examples": dropped[:10]},
        "prompt": {"mode": args.prompt, "seed": args.prompt_seed},
        "summary": summary,
        "asr": asr,
        "verdict": verdict,
        "verdict_reasons": reasons,
        "records": records,
    }
    (out / "results.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps({"status": result["status"], "verdict": verdict, "summary": summary,
                      "asr": asr.get("status"), "reasons": reasons}, indent=1, default=float))
    return 0


@torch.no_grad()
def _decode(mimi, latents: torch.Tensor, device) -> np.ndarray:
    from upb_lab.model import decode_latents

    if latents.shape[0] == 0:
        return np.zeros(0, np.float32)
    audio = decode_latents(mimi, latents[None].to(device), device)
    return audio[0, 0].float().cpu().numpy()


MATCHED_PAIRS = (("student_cfg2", "teacher_cfg2"), ("student", "teacher_cfg1"))


def summarise(records: list[dict]) -> dict:
    def stats(values):
        values = sorted(values)
        if not values:
            return {}
        n = len(values)
        return {"mean": sum(values) / n, "p50": values[n // 2], "min": values[0], "max": values[-1]}

    by_arm: dict[str, list[dict]] = {}
    for record in records:
        by_arm.setdefault(record["arm"], []).append(record)
    summary = {arm: {"frames": stats([r["frames"] for r in rows]),
                     "seconds": stats([r["audio_seconds"] for r in rows]),
                     "max_frames_hit_fraction": sum(r["max_frames_hit"] for r in rows) / len(rows),
                     "rows": len(rows)}
               for arm, rows in by_arm.items()}
    def paired(student_arm: str, reference: str) -> list[float]:
        student = {(r["key"], r["seed"]): r for r in records if r["arm"] == student_arm}
        return [student[(r["key"], r["seed"])]["audio_seconds"] - r["audio_seconds"]
                for r in records if r["arm"] == reference and (r["key"], r["seed"]) in student]

    # matched regime (same cfg on both sides): the comparisons that isolate the interface
    for student_arm, reference in MATCHED_PAIRS:
        deltas = paired(student_arm, reference)
        if deltas:
            summary[f"delta_{student_arm}_vs_{reference}"] = stats(deltas)
    # legacy keys (cfg=1 student against either teacher); the cfg=2 one mixes two regimes
    for reference in ("teacher_cfg1", "teacher_cfg2"):
        deltas = paired("student", reference)
        if deltas:
            summary[f"delta_vs_{reference}"] = stats(deltas)
    return summary


def run_asr(template: str, out: Path, records: list[dict]) -> dict:
    command = template.format(wavs=str(out / "wav"), manifest=str(out / "records.json"),
                              out=str(out / "asr.json"))
    (out / "records.json").write_text(json.dumps(records, indent=1) + "\n")
    proc = subprocess.run(shlex.split(command), capture_output=True, text=True)
    payload = {"status": "FAILED", "command": command, "returncode": proc.returncode,
               "stdout": proc.stdout[-4000:], "stderr": proc.stderr[-4000:]}
    target = out / "asr.json"
    if target.exists():
        payload.update(json.loads(target.read_text()))
        payload.setdefault("status", "MEASURED")
    return payload


def classify(summary: dict, asr: dict) -> tuple[str, list[str]]:
    reasons = []
    hit = sum(v.get("max_frames_hit_fraction", 0.0) for arm, v in summary.items()
              if not arm.startswith("delta")) / max(1, len([a for a in summary if not a.startswith("delta")]))
    if hit > 0.25:
        reasons.append(f"{hit:.2f} of generations hit the frame limit: EOS/duration is not preserved")
    if asr.get("status") != "MEASURED":
        reasons.append("intelligibility not measured: no asr-command (or it failed)")
        return "INCONCLUSIVE_NOT_MEASURED", reasons
    cer = asr.get("cer", {})
    student_arm, reference = next(((s, t) for s, t in MATCHED_PAIRS if cer.get(s) is not None
                                   and cer.get(t) is not None), (None, None))
    if student_arm is None:
        reasons.append("asr output lacks a per-arm CER for a student and the teacher at the same cfg")
        return "INCONCLUSIVE_NOT_MEASURED", reasons
    student, baseline = cer[student_arm], cer[reference]
    delta = student - baseline
    reasons.append(f"CER {student_arm} {student:.4f} vs {reference} {baseline:.4f} (delta {delta:+.4f})")
    if delta <= 0.02 and hit <= 0.25:
        return "VALID_FREE_RUNNING_RETAINED", reasons
    if delta > 0.02:
        return "VALID_FREE_RUNNING_DEGRADED", reasons
    return "INCONCLUSIVE", reasons


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "INFRASTRUCTURE_FAILURE", "error": repr(exc)}), file=sys.stderr)
        raise
