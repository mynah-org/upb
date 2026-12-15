#!/usr/bin/env python3
"""Build deterministic prompt-trim and prompt-swap diagnostic panels.

The target audio, IPA, boundary metadata and row order are preserved. Prompt
variants are explicitly derived: ``trim`` removes only estimated leading and
trailing prompt silence, while ``swap`` selects a deterministic language-matched
donor and records speaker confounding. The bounds are exploratory energy
estimates, not calibrated VAD, so these panels cannot by themselves establish
an EOS or prosody claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: row is not an object")
        for field in ("filename", "language", "prompt_audio", "audio", "ipa"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{path}:{line_no}: missing {field}")
        if "speaker" not in row:
            raise ValueError(f"{path}:{line_no}: missing speaker")
        name = row["filename"]
        if not name.strip() or "\x00" in name or "/" in name or "\\" in name or name in {".", ".."} or ".." in name:
            raise ValueError(f"{path}:{line_no}: unsafe filename {name!r}")
        if "prompt_variant" in row or "prompt_original_audio" in row:
            raise ValueError(f"{path}:{line_no}: derived prompt manifest is not a valid source")
        rows.append(row)
    if not rows:
        raise ValueError("empty manifest")
    if len({row["filename"] for row in rows}) != len(rows):
        raise ValueError("manifest filenames are not unique")
    return rows


def _measure_audio(source: Path) -> tuple[dict[str, Any], Any, int, Any]:
    import soundfile as sf

    try:
        from .stage0_audio import frame_bounds
    except ImportError:  # direct ``python experiments/prosody/...`` execution
        from stage0_audio import frame_bounds

    info = sf.info(str(source))
    audio, sample_rate = sf.read(str(source), dtype="float64", always_2d=True)
    estimate = frame_bounds(audio.mean(axis=1), int(sample_rate))
    estimate.update({"source_subtype": info.subtype, "source_format": info.format,
                     "channels": int(info.channels), "sample_rate": int(sample_rate),
                     "source_samples": int(len(audio))})
    return estimate, audio, int(sample_rate), info


def _edge_rms(audio: Any, start: int, stop: int, peak: float) -> tuple[float | None, float | None]:
    import numpy as np

    if peak <= 0 or stop <= start:
        return None, None
    mono = audio.mean(axis=1)
    hop = max(1, min(320, len(mono)))
    left = mono[start:min(len(mono), start + hop)]
    right = mono[max(0, stop - hop):stop]
    return float(np.sqrt(np.mean(left * left)) / peak), float(np.sqrt(np.mean(right * right)) / peak)


def _trim_prompt(source: Path, destination: Path, safety_s: float) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    estimate, audio, sample_rate, info = _measure_audio(source)
    if not estimate.get("valid") or not sample_rate or not len(audio):
        raise ValueError(f"cannot derive prompt bounds for {source}")
    allowed_subtypes = {
        "WAV": {"PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"},
        "WAVEX": {"PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"},
        "RF64": {"PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"},
        "FLAC": {"PCM_16", "PCM_24"},
    }
    if info.format not in allowed_subtypes or info.subtype not in allowed_subtypes[info.format]:
        raise ValueError(f"unsupported prompt format/subtype ({info.format}, {info.subtype}) for {source}")
    first, last, hop = int(estimate["first_frame"]), int(estimate["last_frame"]), int(estimate["hop"])
    safety_samples = int(round(safety_s * sample_rate))
    start = max(0, first * hop - safety_samples)
    stop = min(len(audio), (last + 1) * hop + safety_samples)
    if stop <= start:
        raise ValueError(f"empty prompt bounds for {source}")
    trimmed = start != 0 or stop != len(audio)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    left_ratio, right_ratio = _edge_rms(audio, start, stop, peak)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not trimmed:
        shutil.copyfile(source, destination)
    else:
        if info.subtype == "PCM_16":
            pcm_dtype = "int16"
        elif info.subtype in {"PCM_24", "PCM_32"}:
            pcm_dtype = "int32"
        else:
            pcm_dtype = "float64"
        pcm_audio, pcm_sample_rate = sf.read(str(source), dtype=pcm_dtype, always_2d=True)
        if int(pcm_sample_rate) != sample_rate or len(pcm_audio) != len(audio):
            raise ValueError(f"source changed while reading prompt {source}")
        sf.write(str(destination), pcm_audio[start:stop], sample_rate, format=info.format, subtype=info.subtype)
    output_info = sf.info(str(destination))
    expected_frames = stop - start
    observed = (output_info.format, output_info.subtype, int(output_info.samplerate),
                int(output_info.channels), int(output_info.frames))
    expected = (info.format, info.subtype, sample_rate, int(info.channels), expected_frames)
    if observed != expected:
        raise ValueError(f"prompt output format mismatch for {source}: expected {expected}, got {observed}")
    return {
        "source_sha256": sha256(source), "output_sha256": sha256(destination),
        "source_format": info.format, "output_format": output_info.format,
        "source_subtype": info.subtype, "output_subtype": output_info.subtype,
        "sample_rate": sample_rate, "source_samples": int(len(audio)), "output_samples": int(stop - start),
        "start_sample": start, "stop_sample": stop, "trimmed": trimmed,
        "trimmed_leading_s": start / sample_rate, "trimmed_trailing_s": (len(audio) - stop) / sample_rate,
        "output_duration_s": (stop - start) / sample_rate, "active_s_est": float(estimate["active_s_est"]),
        "short_active_prompt": float(estimate["active_s_est"]) < 3.0,
        "start_edge_rms_over_peak": left_ratio, "stop_edge_rms_over_peak": right_ratio,
        "instrument": "stage0_audio.energy_20ms_peak5pct", "vad_ground_truth": False,
    }


def _relation(row: dict[str, Any], donor: dict[str, Any]) -> str:
    a, b = row.get("speaker"), donor.get("speaker")
    if a is None or b is None or not str(a).strip() or not str(b).strip():
        return "unknown"
    return "same" if str(a) == str(b) else "changed"


def _canonical_manifest_hash(path: Path) -> str:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row.pop("prompt_audio", None)
        row.pop("prompt_original_audio", None)
        rows.append(row)
    encoded = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()
    return hashlib.sha256(encoded).hexdigest()


def build(source: Path, out_dir: Path, *, safety_s: float = 0.25, make_swap: bool = True) -> dict[str, Any]:
    if not math.isfinite(safety_s) or safety_s < 0:
        raise ValueError("safety_s must be finite and non-negative")
    source, out_dir = source.resolve(), out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {out_dir}")
    rows = load_rows(source)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.tmp-", dir=str(out_dir.parent)))
    try:
        variants: dict[str, dict[str, Any]] = {}
        prompt_metrics: dict[int, dict[str, Any]] = {}
        for index, row in enumerate(rows):
            prompt = Path(row["prompt_audio"]).resolve()
            target = Path(row["audio"]).resolve()
            if not prompt.is_file():
                raise FileNotFoundError(prompt)
            if not target.is_file():
                raise FileNotFoundError(target)
            if prompt == target:
                raise ValueError(f"row {row['filename']}: prompt_audio is target audio")
            split = row.get("split") or {}
            if row.get("self_prompt") and split:
                ps, ts = split.get("prompt_s"), split.get("target_start_s")
                if ps is None or ts is None or float(ts) < float(ps):
                    raise ValueError(f"row {row['filename']}: invalid self-split timing")
            if row.get("prompt_ipa") is not None and str(row["prompt_ipa"]).strip() == str(row["ipa"]).strip():
                raise ValueError(f"row {row['filename']}: prompt_ipa shares target text")
            prompt_metrics[index], _, _, _ = _measure_audio(prompt)

        trim_rows, trim_meta = [], []
        for index, row in enumerate(rows):
            source_prompt = Path(row["prompt_audio"]).resolve()
            suffix = ".flac" if prompt_metrics[index]["source_format"] == "FLAC" else ".wav"
            temp_prompt = staging / "trim" / "audio" / f"{index:04d}__{row['filename']}{suffix}"
            final_prompt = out_dir / "trim" / "audio" / f"{index:04d}__{row['filename']}{suffix}"
            info = _trim_prompt(source_prompt, temp_prompt, safety_s)
            out = dict(row)
            out.update({"prompt_audio": str(final_prompt), "prompt_variant": "trim",
                        "prompt_original_audio": str(source_prompt), "self_prompt": False})
            out.pop("split", None)
            out.pop("prompt_duration", None)
            out.pop("prompt_policy", None)
            trim_rows.append(out)
            trim_meta.append({"row_index": index, "filename": row["filename"], "language": row["language"],
                              "original_self_prompt": row.get("self_prompt"), "original_split": row.get("split"), **info})
        trim_manifest = staging / "trim" / "manifest.jsonl"
        trim_manifest.parent.mkdir(parents=True, exist_ok=True)
        trim_manifest.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in trim_rows), encoding="utf-8")
        trim_metadata = staging / "trim" / "metadata.jsonl"
        trim_metadata.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in trim_meta), encoding="utf-8")
        variants["trim"] = {"manifest": "trim/manifest.jsonl", "manifest_sha256": sha256(trim_manifest),
                             "canonical_manifest_sha256": _canonical_manifest_hash(trim_manifest), "metadata": "trim/metadata.jsonl",
                             "metadata_sha256": sha256(trim_metadata), "rows": len(trim_rows),
                             "trimmed": sum(bool(m["trimmed"]) for m in trim_meta)}

        if make_swap:
            by_language: dict[str, list[int]] = defaultdict(list)
            for i, row in enumerate(rows):
                by_language[row["language"]].append(i)
            swap_rows, swap_meta = [], []
            for index, row in enumerate(rows):
                candidates = [i for i in by_language[row["language"]]
                              if i != index and Path(rows[i]["prompt_audio"]).resolve() != Path(row["prompt_audio"]).resolve()
                              and Path(rows[i]["prompt_audio"]).resolve() != Path(row["audio"]).resolve()
                              and not (rows[i].get("prompt_ipa") is not None and str(rows[i]["prompt_ipa"]).strip() == str(row["ipa"]).strip())]
                out = dict(row)
                meta = {"row_index": index, "filename": row["filename"], "language": row["language"],
                        "source_metrics": prompt_metrics[index], "swap_eligible": False}
                def clean(i: int) -> bool:
                    m = prompt_metrics[i]
                    return m.get("leading_s_est", 999) <= 0.30 and m.get("trailing_s_est", 999) <= 0.50 and m.get("active_s_est", 0) >= 3.0

                clean_candidates = [i for i in candidates if clean(i)]
                if clean_candidates:
                    def rank(i: int) -> tuple[Any, ...]:
                        m = prompt_metrics[i]
                        relation = _relation(row, rows[i])
                        return (relation != "same", max(m.get("leading_s_est", 999), m.get("trailing_s_est", 999)),
                                m.get("leading_s_est", 999) + m.get("trailing_s_est", 999), -m.get("active_s_est", 0), rows[i]["filename"])
                    same_speaker = [i for i in clean_candidates if _relation(row, rows[i]) == "same"]
                    pool = same_speaker or clean_candidates
                    # A repeated prompt path is one donor, not several independent donors.
                    ordered = sorted(pool, key=rank)
                    unique: dict[str, int] = {}
                    for i in ordered:
                        unique.setdefault(str(Path(rows[i]["prompt_audio"]).resolve()), i)
                    ordered = list(unique.values())
                    donor_index = ordered[int(hashlib.sha256(row["filename"].encode()).hexdigest(), 16) % len(ordered)]
                    donor = rows[donor_index]
                    relation = _relation(row, donor)
                    out.update({"prompt_audio": str(Path(donor["prompt_audio"]).resolve()), "prompt_variant": "language_matched_swap",
                                "prompt_original_audio": row["prompt_audio"], "prompt_donor_filename": donor["filename"],
                                "prompt_donor_speaker": donor.get("speaker"), "self_prompt": False})
                    out.pop("split", None)
                    out.pop("prompt_ipa", None)
                    out.pop("prompt_text", None)
                    out.pop("prompt_duration", None)
                    out.pop("prompt_policy", None)
                    meta.update({"donor_index": donor_index, "donor_filename": donor["filename"], "donor_metrics": prompt_metrics[donor_index],
                                 "speaker_relation": relation, "speaker_confounded": relation != "same", "donor_clean": True,
                                 "swap_eligible": True})
                else:
                    out["prompt_variant"] = "language_matched_swap_skipped"
                    meta.update({"donor_index": None, "donor_filename": None, "donor_metrics": None,
                                 "speaker_relation": "not_applicable", "speaker_confounded": None,
                                 "skip_reason": "no_distinct_clean_language_prompt", "donor_clean": False})
                swap_meta.append(meta)
                if meta["swap_eligible"]:
                    swap_rows.append(out)
            swap_manifest = staging / "swap" / "manifest.jsonl"
            swap_manifest.parent.mkdir(parents=True, exist_ok=True)
            swap_manifest.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in swap_rows), encoding="utf-8")
            swap_metadata = staging / "swap" / "metadata.jsonl"
            swap_metadata.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in swap_meta), encoding="utf-8")
            variants["swap"] = {"manifest": "swap/manifest.jsonl", "manifest_sha256": sha256(swap_manifest),
                                 "canonical_manifest_sha256": _canonical_manifest_hash(swap_manifest), "metadata": "swap/metadata.jsonl",
                                 "metadata_sha256": sha256(swap_metadata), "input_rows": len(rows), "rows": len(swap_rows),
                                 "eligible": sum(bool(m["swap_eligible"]) for m in swap_meta),
                                 "speaker_confounded": sum(bool(m["speaker_confounded"]) for m in swap_meta),
                                 "clean_donors": sum(bool(m.get("donor_clean")) for m in swap_meta),
                                 "unique_donors": len({m["donor_filename"] for m in swap_meta if m.get("donor_filename")}),
                                 "policy": "deterministic clean donor within language; skipped when no distinct clean prompt"}

        receipt = {
            "schema": "upb-prosody-prompt-variants/2", "status": "EXPLORATORY",
            "source": {"path": str(source), "sha256": sha256(source), "rows": len(rows)},
            "builder": "experiments/prosody/build_prompt_variants.py", "builder_sha256": sha256(Path(__file__).resolve()),
            "stage0_audio_sha256": sha256(Path(__file__).with_name("stage0_audio.py")), "safety_s": safety_s,
            "objective": "separate inference-time prompt silence/identity effects from target-tail hypotheses without changing target audio or IPA",
            "instrument": "stage0_audio.energy_20ms_peak5pct", "vad_ground_truth": False, "variants": variants,
            "invariants": ["target audio", "IPA", "language", "row order", "decoder settings (external)"],
            "consumer_contract": "eval_upb_native.select_prompt consumes prompt_audio; derived rows clear self_prompt and split because the prompt is no longer a self-split",
        }
        (staging / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if out_dir.exists():
            raise FileExistsError(f"output appeared during build: {out_dir}")
        os.replace(staging, out_dir)
        return receipt
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--safety-s", type=float, default=0.25)
    ap.add_argument("--no-swap", action="store_true")
    args = ap.parse_args(argv)
    receipt = build(args.manifest, args.out_dir, safety_s=args.safety_s, make_swap=not args.no_swap)
    print(json.dumps({"status": receipt["status"], "rows": receipt["source"]["rows"], "variants": receipt["variants"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
