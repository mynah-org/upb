#!/usr/bin/env python3
"""Run STIT plus a fail-closed paired readout for the EMA causal suite.

This consumes completed generation directories and sidecars only. It never
generates audio and never writes inside a generation directory. The
energy-envelope localization is heuristic: pause centres are normalized to the
active speech span, then compared with target word-boundary fractions without
claiming a generated word alignment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Any


FIELDS = ("duration_s", "active_s_est", "trail_s_est", "pause_count_40ms", "pause_count_160ms", "max_pause_s")
ALLOWED_ARMS = {"shifted_position", "type_swap", "unknown_boundary", "null_known_true", "baseline_seeds"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def measure(path: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    total = len(x) / float(sr)
    hop = max(1, int(round(0.02 * sr)))
    n = len(x) // hop
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if n < 3 or not np.isfinite(x).all() or peak == 0.0:
        return {"valid": False, "duration_s": total, "active_s_est": 0.0, "trail_s_est": total,
                "pause_count_40ms": 0, "pause_count_160ms": 0, "max_pause_s": 0.0,
                "pause_centres_active": [], "pause_centres_160_active": []}
    frames = x[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    threshold = max(float(rms.max()) * 0.05, 1e-4)
    active = rms > threshold
    idx = np.flatnonzero(active)
    if not len(idx):
        return {"valid": False, "duration_s": total, "active_s_est": 0.0, "trail_s_est": total,
                "pause_count_40ms": 0, "pause_count_160ms": 0, "max_pause_s": 0.0,
                "pause_centres_active": [], "pause_centres_160_active": []}
    first, last = int(idx[0]), int(idx[-1])
    pauses = []
    i = first
    while i <= last:
        if active[i]:
            i += 1
            continue
        j = i
        while j <= last and not active[j]:
            j += 1
        seconds = (j - i) * hop / sr
        center = ((i + j) / 2.0 - first) / max(1.0, last - first + 1)
        pauses.append((seconds, center))
        i = j
    centers40 = [center for seconds, center in pauses if seconds >= 0.04]
    centers160 = [center for seconds, center in pauses if seconds >= 0.16]
    return {"valid": True, "duration_s": total, "active_s_est": (last - first + 1) * hop / sr,
            "lead_s_est": first * hop / sr, "trail_s_est": max(0.0, total - (last + 1) * hop / sr),
            "pause_count_40ms": len(centers40), "pause_count_160ms": len(centers160),
            "max_pause_s": max((x[0] for x in pauses), default=0.0),
            "pause_centres_active": centers40, "pause_centres_160_active": centers160}


def spec(value: str) -> tuple[str, Path]:
    name, path = value.split("=", 1)
    if not name or not path:
        raise ValueError(f"bad name=path spec {value!r}")
    return name, Path(path)


def stit_manifest(run_name: str, run_dir: Path, out_dir: Path) -> Path:
    result = load_json(run_dir / "results.json")
    eval_rows = {r["filename"]: r for r in load_jsonl(run_dir / "eval_manifest.jsonl")}
    out = out_dir / "generation.jsonl"
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for rec in result.get("records", []):
        ev = eval_rows.get(rec["filename"])
        if ev is None:
            raise RuntimeError(f"missing eval row for {rec['filename']}")
        audio = run_dir / rec["wav_file"]
        if not audio.is_file():
            raise RuntimeError(f"missing generated audio {audio}")
        rows.append({"item": f"{rec['filename']}|{rec['condition']}|s{rec.get('seed')}", "system": run_name,
                     "audio": str(audio), "seed": rec.get("seed"), "lang": rec.get("language"),
                     "ipa": rec.get("ipa"), "target_ipa": rec.get("ipa"), "condition": rec.get("condition"),
                     "kind": "sentence", "settings": result.get("effective_config", {}),
                     "voice_prompt": ev.get("prompt_audio"), "hit_cap": rec.get("hit_max_frames"),
                     "frames": rec.get("frames"), "source_filename": rec.get("filename"),
                     "source_duration_s": ev.get("duration")})
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in rows), encoding="utf-8")
    return out


def run_stit(run_name: str, run_dir: Path, stit_root: Path) -> dict[str, Any]:
    artifact_dir = stit_root / run_name
    artifact_dir.mkdir(parents=True, exist_ok=True)
    manifest = stit_manifest(run_name, run_dir, artifact_dir)
    obs = artifact_dir / "observations.jsonl"
    report = artifact_dir / "report.json"
    if obs.exists() or report.exists():
        raise FileExistsError(f"refusing to overwrite STIT artifacts for {run_name}")
    # Pinned STIT only (docs/PINS.md commit 8b9631f, deployed ~/upb-runtime/stit/current/src):
    # the dbc3e51 research lineage is NOT the pin and must not be the silent default.
    package = Path(os.environ.get("UPB_STIT_PACKAGE", str(Path.home() / "upb-runtime/stit/current/src")))
    if not (package / "stit").is_dir():
        raise RuntimeError(f"STIT package is missing: {package}")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(package) + os.pathsep + env.get("PYTHONPATH", "")
    command = [sys.executable, "-m", "stit.cli", "observe-audio", str(manifest),
               "--obs-out", str(obs), "--out", str(report), "--format", "json"]
    proc = subprocess.run(command, env=env, text=True, capture_output=True)
    if not report.is_file():
        raise RuntimeError(f"STIT produced no report for {run_name}: {proc.stderr[-1000:]}")
    data = load_json(report)
    if proc.returncode not in (0, 1, 2) or data.get("verdict") not in {"PASS", "WARNING", "FAIL", "HOLD", "NOT_MEASURED"}:
        raise RuntimeError(f"unexpected STIT result for {run_name}: rc={proc.returncode} verdict={data.get('verdict')!r}")
    return {"run": run_name, "stit_package": str(package),
            "manifest": str(manifest.relative_to(stit_root)), "manifest_sha256": sha256(manifest),
            "report": str(report.relative_to(stit_root)), "report_sha256": sha256(report),
            "exit_code": proc.returncode, "verdict": data.get("verdict"),
            "observations": data.get("observations"), "counts": data.get("counts", {})}


def audio_records(run_dir: Path) -> tuple[dict[tuple[str, int], dict], dict[str, dict], dict]:
    result = load_json(run_dir / "results.json")
    if result.get("status") != "COMPLETE":
        raise RuntimeError(f"generation is not COMPLETE: {run_dir}")
    eval_rows_list = load_jsonl(run_dir / "eval_manifest.jsonl")
    eval_rows = {}
    for row in eval_rows_list:
        if row["filename"] in eval_rows:
            raise RuntimeError(f"duplicate eval filename {row['filename']} in {run_dir}")
        eval_rows[row["filename"]] = row
    out = {}
    for rec in result.get("records", []):
        key = (str(rec["filename"]), int(rec["seed"]))
        if key in out:
            raise RuntimeError(f"duplicate generation key {key} in {run_dir}")
        if key[0] not in eval_rows:
            raise RuntimeError(f"missing eval row for {key} in {run_dir}")
        out[key] = {"record": {**rec, "_run_dir": str(run_dir)}, "metric": measure(run_dir / rec["wav_file"]),
                    "eval": eval_rows[key[0]]}
    return out, eval_rows, result


def usable(x: dict, field: str) -> bool:
    return bool(x["metric"].get("valid")) and int(x["record"].get("frames", 0)) > 0 and field in x["metric"]


def mean_delta(rows: list[tuple[dict, dict]], field: str) -> dict[str, Any]:
    vals = [float(a["metric"][field]) - float(b["metric"][field]) for a, b in rows if usable(a, field) and usable(b, field)]
    absolute = [abs(value) for value in vals]
    return {"attempted": len(rows), "valid": len(vals), "abstained": len(rows) - len(vals),
            "mean_arm_minus_baseline": fmean(vals) if vals else None,
            "median_arm_minus_baseline": median(vals) if vals else None,
            "mean_abs_delta": fmean(absolute) if absolute else None,
            "median_abs_delta": median(absolute) if absolute else None}


def expected_internal(eval_row: dict) -> list[tuple[int, str, float]]:
    events = eval_row.get("boundary_events") or []
    n = len(str(eval_row.get("ipa", "")).split())
    return [(i, event, (i + 1) / n) for i, event in enumerate(events[:-1]) if event is not None and n]


def local_pause(row: dict, target_eval: dict | None = None) -> dict[str, Any]:
    expected = expected_internal(target_eval or row["eval"])
    centers = row["metric"].get("pause_centres_160_active", []) if row["metric"].get("valid") else []
    distances = [min((abs(center - fraction) for center in centers), default=None) for _, _, fraction in expected]
    hits = [distance is not None and distance <= 0.15 for distance in distances]
    nearest_centres = [min(centers, key=lambda center: abs(center - fraction), default=None) for _, _, fraction in expected]
    return {"expected_internal_boundaries": len(expected), "pause_centres_160_active": centers,
            "nearest_centres": nearest_centres,
            "matched_boundary_hits": sum(hits), "matched_boundary_rate": (sum(hits) / len(hits)) if hits else None,
            "nearest_distance_mean": fmean([x for x in distances if x is not None]) if any(x is not None for x in distances) else None}


def localization_delta(rows: list[tuple[dict, dict, dict]], arm_name: str,
                       position_metadata: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    rates, displacements, aligned_displacements, table = [], [], [], defaultdict(list)
    distance_table = defaultdict(list)
    attempted_targets = 0
    attempted_boundaries = 0
    effect_boundaries = 0
    paired_pause_boundaries = 0
    arm_no_pause_boundaries = 0
    base_no_pause_boundaries = 0
    paired_distance_rows = 0
    arm_only_pause_rows = 0
    baseline_only_pause_rows = 0
    neither_pause_rows = 0
    shift_noop_internal_rows = 0
    effect_rows = 0
    position_probe = arm_name == "shifted_position" or position_metadata is not None
    for arm, base, meta in rows:
        original_target = base["eval"]
        position_meta = position_metadata.get(str(original_target.get("filename"))) if position_metadata else None
        if position_metadata is not None and position_meta is None:
            raise RuntimeError(f"position reference is missing {original_target.get('filename')}")
        effect_meta = position_meta or meta
        if position_probe:
            arm_target = dict(original_target)
            events_after = effect_meta.get("events_after")
            if not isinstance(events_after, list) or len(events_after) != len(original_target.get("boundary_events") or []):
                raise RuntimeError(f"position reference has no valid events_after for {original_target.get('filename')}")
            arm_target["boundary_events"] = events_after
            arm_target["boundary_known"] = effect_meta.get("known_after")
        else:
            arm_target = original_target
        expected = expected_internal(original_target)
        if not expected:
            continue
        attempted_targets += 1
        attempted_boundaries += len(expected)
        if position_probe and not effect_meta.get("shift_applied"):
            shift_noop_internal_rows += 1
            continue
        effect_rows += 1
        effect_boundaries += len(expected)
        if not usable(arm, "pause_count_160ms") or not usable(base, "pause_count_160ms"):
            continue
        arm_original = local_pause(arm, original_target)
        base_original = local_pause(base, original_target)
        arm_requested = local_pause(arm, arm_target)
        if position_probe:
            base_requested = local_pause(base, arm_target)
            table["arm_vs_original"].append(arm_original["matched_boundary_rate"] or 0.0)
            table["arm_vs_shifted"].append(arm_requested["matched_boundary_rate"] or 0.0)
            table["baseline_vs_original"].append(base_original["matched_boundary_rate"] or 0.0)
            table["baseline_vs_shifted"].append(base_requested["matched_boundary_rate"] or 0.0)
        else:
            table["arm_vs_original"].append(arm_original["matched_boundary_rate"] or 0.0)
            table["baseline_vs_original"].append(base_original["matched_boundary_rate"] or 0.0)
        n_words = max(1, len(str(original_target.get("ipa", "")).split()))
        internal_count = max(1, len(original_target.get("boundary_events") or []) - 1)
        base_requested = local_pause(base, arm_target)
        arm_original_distance = arm_original["nearest_distance_mean"]
        base_original_distance = base_original["nearest_distance_mean"]
        if arm_original_distance is not None and base_original_distance is not None:
            paired_distance_rows += 1
        elif arm_original_distance is not None:
            arm_only_pause_rows += 1
        elif base_original_distance is not None:
            baseline_only_pause_rows += 1
        else:
            neither_pause_rows += 1
        if arm_original_distance is not None and base_original_distance is not None:
            distance_table["arm_vs_original"].append(arm_original_distance)
            distance_table["baseline_vs_original"].append(base_original_distance)
            if position_probe:
                arm_shift_distance = arm_requested["nearest_distance_mean"]
                base_shift_distance = base_requested["nearest_distance_mean"]
                if arm_shift_distance is not None and base_shift_distance is not None:
                    distance_table["arm_vs_shifted"].append(arm_shift_distance)
                    distance_table["baseline_vs_shifted"].append(base_shift_distance)
        for (word_idx, _, original_fraction), a_center, b_center in zip(
                expected, arm_original["nearest_centres"], base_original["nearest_centres"]):
            if a_center is None:
                arm_no_pause_boundaries += 1
            if b_center is None:
                base_no_pause_boundaries += 1
            if a_center is not None and b_center is not None:
                paired_pause_boundaries += 1
                delta = a_center - b_center
                displacements.append(delta)
                if position_probe:
                    shifted_index = (word_idx + 1) % internal_count
                    shifted_fraction = (shifted_index + 1) / n_words
                    direction = (shifted_fraction > original_fraction) - (shifted_fraction < original_fraction)
                    if direction:
                        aligned_displacements.append(delta * direction)
        rates.append((arm_original["matched_boundary_rate"] or 0.0) - (base_original["matched_boundary_rate"] or 0.0))
    interaction = None
    if position_probe:
        means = {key: fmean(values) for key, values in table.items() if values}
        if all(key in means for key in ("arm_vs_shifted", "arm_vs_original", "baseline_vs_shifted", "baseline_vs_original")):
            interaction = ((means["arm_vs_shifted"] - means["arm_vs_original"])
                           - (means["baseline_vs_shifted"] - means["baseline_vs_original"]))
    distance_interaction = None
    if position_probe:
        means = {key: fmean(values) for key, values in distance_table.items() if values}
        if all(key in means for key in ("arm_vs_shifted", "arm_vs_original", "baseline_vs_shifted", "baseline_vs_original")):
            distance_interaction = ((means["arm_vs_shifted"] - means["arm_vs_original"])
                                    - (means["baseline_vs_shifted"] - means["baseline_vs_original"]))
    return {"target_rows": attempted_targets, "effect_rows": effect_rows,
            "shift_noop_internal_rows_excluded": shift_noop_internal_rows,
            "eligible_rows": len(rates), "abstained_rows": effect_rows - len(rates),
            "attempted_boundaries": attempted_boundaries,
            "paired_pause_boundaries": paired_pause_boundaries,
            "effect_boundaries": effect_boundaries,
            "shift_noop_internal_boundaries_excluded": attempted_boundaries - effect_boundaries,
            "abstained_boundaries": effect_boundaries - paired_pause_boundaries,
            "arm_no_pause_boundaries": arm_no_pause_boundaries,
            "baseline_no_pause_boundaries": base_no_pause_boundaries,
            "mean_rate_change_arm_minus_baseline": fmean(rates) if rates else None,
            "median_rate_change_arm_minus_baseline": median(rates) if rates else None,
            "mean_signed_pause_centre_displacement": fmean(displacements) if displacements else None,
            "mean_abs_pause_centre_displacement": fmean(abs(x) for x in displacements) if displacements else None,
            "mean_direction_aligned_displacement": fmean(aligned_displacements) if aligned_displacements else None,
            "direction_aligned_boundary_count": len(aligned_displacements),
            "position_2x2_interaction": interaction,
            "position_2x2_distance_interaction": distance_interaction,
            "paired_distance_rows": paired_distance_rows,
            "arm_only_pause_rows": arm_only_pause_rows,
            "baseline_only_pause_rows": baseline_only_pause_rows,
            "neither_pause_rows": neither_pause_rows,
            "position_2x2_distance": {key: {"n": len(values), "mean": fmean(values) if values else None}
                                      for key, values in sorted(distance_table.items())},
            "position_2x2": {key: {"n": len(values), "mean": fmean(values) if values else None}
                             for key, values in sorted(table.items())}}


def sidecar(path: Path) -> dict[str, dict[str, Any]]:
    rows = load_jsonl(path)
    by_name = {}
    for row in rows:
        name = str(row.get("filename"))
        if name in by_name:
            raise RuntimeError(f"duplicate sidecar filename {name}")
        by_name[name] = row
    return by_name


def identity(a: dict, b: dict) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf
    xa, sra = sf.read(Path(a["record"]["_run_dir"]) / a["record"]["wav_file"], dtype="float32")
    xb, srb = sf.read(Path(b["record"]["_run_dir"]) / b["record"]["wav_file"], dtype="float32")
    if sra != srb or xa.shape != xb.shape:
        return {"identical": False, "max_abs_diff": None}
    diff = np.abs(xa.astype("float64") - xb.astype("float64"))
    return {"identical": bool(np.array_equal(xa, xb)), "max_abs_diff": float(diff.max()) if diff.size else 0.0}


def pair_summary(name: str, arm: dict, base: dict, metadata_path: Path,
                 position_metadata: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    meta = sidecar(metadata_path)
    if not meta:
        raise RuntimeError(f"empty sidecar {metadata_path}")
    if set(meta) != {key[0] for key in arm}:
        raise RuntimeError(f"sidecar/generation filename set differs for {name}")
    if set(arm) != set(base):
        missing_arm = sorted(set(base) - set(arm))
        missing_base = sorted(set(arm) - set(base))
        raise RuntimeError(f"unpaired generation keys for {name}: arm_missing={missing_arm[:3]} baseline_missing={missing_base[:3]}")
    all_pairs = []
    for key, a in arm.items():
        b = base.get(key)
        if b is None:
            raise RuntimeError(f"missing baseline row for {name}: {key}")
        m = meta.get(key[0])
        if m is None:
            raise RuntimeError(f"generation filename {key[0]} absent from sidecar {metadata_path}")
        for field in ("ipa", "language", "prompt_audio", "speaker", "audio", "duration", "split",
                      "boundary_events", "boundary_known"):
            if a["eval"].get(field) != b["eval"].get(field):
                if field in {"boundary_events", "boundary_known"}:
                    continue
                raise RuntimeError(f"matched metadata changed for {key}: {field}")
        if b["eval"].get("boundary_events") != m.get("events_before") or b["eval"].get("boundary_known") != m.get("known_before"):
            raise RuntimeError(f"baseline manifest does not match sidecar source for {key}")
        if a["eval"].get("boundary_events") != m.get("events_after") or a["eval"].get("boundary_known") != m.get("known_after"):
            raise RuntimeError(f"variant manifest does not match sidecar for {key}")
        all_pairs.append((a, b, m))
    if not all_pairs:
        raise RuntimeError(f"no paired rows for {name}")
    if len(all_pairs) != len(meta):
        raise RuntimeError(f"unpaired sidecar rows for {name}: pairs={len(all_pairs)} metadata={len(meta)}")
    eval_pairs = [(a, b, m) for a, b, m in all_pairs if not m.get("sentinel_excluded")]
    if not eval_pairs:
        raise RuntimeError(f"all rows excluded for {name}")
    out: dict[str, Any] = {"arm": name, "paired_rows": len(eval_pairs), "attempted_rows": len(all_pairs),
                           "missing_arm_or_baseline": len(arm) + len(base) - 2 * len(all_pairs),
                           "metadata_sha256": sha256(metadata_path),
                           "deltas": {f: mean_delta([(a, b) for a, b, _ in eval_pairs], f) for f in FIELDS},
                           "localization": localization_delta([(a, b, m) for a, b, m in eval_pairs], name, position_metadata),
                           "sentinel_excluded_rows": sum(bool(m.get("sentinel_excluded")) for _, _, m in all_pairs),
                           "generation_health": {
                               "evaluator_empty_frames": sum(int(a["record"].get("frames", 0)) <= 0 for a, _, _ in all_pairs),
                               "baseline_evaluator_empty_frames": sum(int(b["record"].get("frames", 0)) <= 0 for _, b, _ in all_pairs),
                               "local_rms_energy_empty": sum(not bool(a["metric"].get("valid")) for a, _, _ in all_pairs),
                               "baseline_local_rms_energy_empty": sum(not bool(b["metric"].get("valid")) for _, b, _ in all_pairs),
                               "hit_max_frames": sum(bool(a["record"].get("hit_max_frames")) for a, _, _ in all_pairs),
                               "baseline_hit_max_frames": sum(bool(b["record"].get("hit_max_frames")) for _, b, _ in all_pairs),
                           }}
    by_lang = defaultdict(list)
    for a, b, _ in eval_pairs:
        by_lang[str(b["eval"].get("language"))].append((a, b))
    out["by_language"] = {lang: {"attempted": len(rows), "deltas": {f: mean_delta(rows, f) for f in FIELDS}}
                           for lang, rows in sorted(by_lang.items())}
    no_event = [(a, b, m) for a, b, m in eval_pairs if m.get("source_stratum") == "no_event"]
    internal = [(a, b, m) for a, b, m in eval_pairs if m.get("source_stratum") in {"internal_only", "internal_and_final"}]
    out["no_event_control"] = {"n": len(no_event), "deltas": {f: mean_delta([(a, b) for a, b, _ in no_event], f) for f in FIELDS}}
    event_bearing = [(a, b, m) for a, b, m in eval_pairs if m.get("source_stratum") != "no_event"]
    final_only = [(a, b, m) for a, b, m in eval_pairs if m.get("source_stratum") == "final_only"]
    out["internal_event_stratum"] = {"n": len(internal), "deltas": {f: mean_delta([(a, b) for a, b, _ in internal], f) for f in FIELDS}}
    out["event_bearing_stratum"] = {"n": len(event_bearing), "deltas": {f: mean_delta([(a, b) for a, b, _ in event_bearing], f) for f in FIELDS}}
    out["final_only_stratum"] = {"n": len(final_only), "deltas": {f: mean_delta([(a, b) for a, b, _ in final_only], f) for f in FIELDS}}
    out["strata"] = dict(Counter(m.get("source_stratum") for _, _, m in eval_pairs))
    if name == "shifted_position":
        applied = [(a, b, m) for a, b, m in eval_pairs if m.get("shift_applied")]
        held = [(a, b, m) for a, b, m in eval_pairs if not m.get("shift_applied")]
        out["shift_applied"] = {"n": len(applied), "deltas": {f: mean_delta([(a, b) for a, b, _ in applied], f) for f in FIELDS}}
        out["shift_held_control"] = {"n": len(held), "deltas": {f: mean_delta([(a, b) for a, b, _ in held], f) for f in FIELDS}}
    if name == "type_swap":
        groups = {"major_only": [], "minor_only": [], "mixed_minor_and_major": []}
        for a, b, m in eval_pairs:
            types = set(m.get("event_types_before", []))
            if types == {"major"}: groups["major_only"].append((a, b))
            elif types == {"minor"}: groups["minor_only"].append((a, b))
            elif types == {"major", "minor"}: groups["mixed_minor_and_major"].append((a, b))
        out["type_swap_strata"] = {k: {"n": len(v), "deltas": {f: mean_delta(v, f) for f in FIELDS}}
                                   for k, v in groups.items()}
    if name == "unknown_boundary":
        event = [(a, b) for a, b, m in eval_pairs if m.get("source_stratum") != "no_event"]
        control_candidates = [m for _, _, m in eval_pairs if m.get("source_stratum") == "no_event"]
        control = [(a, b) for a, b, m in eval_pairs
                   if m.get("source_stratum") == "no_event" and m.get("known_before") != m.get("known_after")]
        unchanged_controls = [m for m in control_candidates if m.get("known_before") == m.get("known_after")]
        did = {}
        for f in FIELDS:
            event_delta = mean_delta(event, f)
            control_delta = mean_delta(control, f)
            did[f] = {"event_n": len(event), "control_n": len(control),
                      "unchanged_no_event_control_n": len(unchanged_controls),
                      "event": event_delta, "control": control_delta,
                      "did": (event_delta["mean_arm_minus_baseline"] - control_delta["mean_arm_minus_baseline"])
                      if event_delta["mean_arm_minus_baseline"] is not None and control_delta["mean_arm_minus_baseline"] is not None else None}
        out["boundary_known_difference_in_difference"] = did
    checks = []
    for a, b, m in all_pairs:
        if name in {"shifted_position", "type_swap"}:
            eligible = not m.get("shift_applied") if name == "shifted_position" else m.get("source_stratum") == "no_event"
        elif name == "unknown_boundary":
            eligible = bool(m.get("sentinel_excluded")) or (
                m.get("source_stratum") == "no_event" and
                m.get("events_after") == m.get("events_before") and
                m.get("known_after") == m.get("known_before"))
        else:
            eligible = bool(m.get("sentinel_excluded")) or m.get("source_stratum") == "no_event"
        if eligible:
            if m.get("events_after") != m.get("events_before") or m.get("known_after") != m.get("known_before"):
                raise RuntimeError(f"identity control is not a metadata no-op for {name}: {m.get('filename')}")
            checks.append(identity(a, b))
    finite_diffs = [x["max_abs_diff"] for x in checks if x["max_abs_diff"] is not None]
    control = {"n": len(checks), "identical": sum(x["identical"] for x in checks),
               "different": sum(not x["identical"] for x in checks),
               "shape_or_sr_mismatch": sum(x["max_abs_diff"] is None for x in checks),
               "max_abs_diff": max(finite_diffs) if finite_diffs else None}
    out["sample_identity_control"] = control
    out["sample_identity_control_pass"] = control["n"] > 0 and control["different"] == 0
    return out


def direct_unknown_known_summary(unknown: dict, null_known: dict, metadata_path: Path) -> dict[str, Any]:
    meta = sidecar(metadata_path)
    if set(unknown) != set(null_known) or set(meta) != {key[0] for key in unknown}:
        raise RuntimeError("unknown/null-known-true direct comparison is not fully paired")
    groups = defaultdict(list)
    known_changed_rows = 0
    for key, unknown_row in unknown.items():
        null_row = null_known[key]
        for field in ("ipa", "language", "prompt_audio", "speaker", "audio", "duration", "split"):
            if unknown_row["eval"].get(field) != null_row["eval"].get(field):
                raise RuntimeError(f"unknown/null-known-true metadata mismatch for {key}: {field}")
        row_meta = meta[key[0]]
        if row_meta.get("sentinel_excluded"):
            continue
        n_words = len(str(unknown_row["eval"].get("ipa", "")).split())
        expected_null_events = [None] * n_words
        if unknown_row["eval"].get("boundary_events") != expected_null_events or null_row["eval"].get("boundary_events") != expected_null_events:
            raise RuntimeError(f"unknown/null-known-true event labels are not null for {key}")
        known_changed = unknown_row["eval"].get("boundary_known") != null_row["eval"].get("boundary_known")
        known_changed_rows += int(known_changed)
        stratum = "no_event" if row_meta.get("source_stratum") == "no_event" else "event_bearing"
        groups[stratum].append((unknown_row, null_row))
    return {"estimand": "unknown_boundary_minus_null_known_true", "metadata_sha256": sha256(metadata_path),
            "known_changed_rows": known_changed_rows,
            "by_stratum": {key: {"n": len(rows), "deltas": {f: mean_delta(rows, f) for f in FIELDS}}
                            for key, rows in sorted(groups.items())}}


def seed_variation(records: dict[tuple[str, int], dict], baseline: dict[tuple[str, int], dict],
                   position_metadata: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    by_seed = defaultdict(dict)
    for (filename, seed), record in records.items():
        by_seed[seed][filename] = record
    reference = {filename: record for (filename, seed), record in baseline.items() if seed == 11}
    if not reference:
        raise RuntimeError("existing baseline has no seed 11 reference")
    non_reference_seeds = sorted(seed for seed in by_seed if seed != 11)
    if not non_reference_seeds:
        raise RuntimeError("multi-seed baseline has no non-reference seed")
    out = {}
    for seed, rows in sorted(by_seed.items()):
        if seed == 11:
            continue
        if set(rows) != set(reference):
            raise RuntimeError(f"multi-seed baseline seed {seed} does not have the exact seed-11 filename set")
        triples = []
        for filename in sorted(reference):
            a, b = rows[filename], reference[filename]
            for field in ("ipa", "language", "prompt_audio", "speaker", "audio", "duration", "split",
                          "boundary_events", "boundary_known"):
                if a["eval"].get(field) != b["eval"].get(field):
                    raise RuntimeError(f"seed {seed} manifest mismatch for {filename}: {field}")
            eval_row = b["eval"]
            events = list(eval_row.get("boundary_events") or [])
            positions = [i for i, event in enumerate(events) if event is not None]
            if not positions:
                stratum = "no_event"
            elif positions == [len(events) - 1]:
                stratum = "final_only"
            elif len(events) > 1 and len(events) - 1 not in positions:
                stratum = "internal_only"
            else:
                stratum = "internal_and_final"
            triples.append((a, b, {"source_stratum": stratum, "event_types_before": sorted({x for x in events if x is not None}),
                                  "events_before": events, "events_after": events,
                                  "known_before": list(eval_row.get("boundary_known") or []),
                                  "known_after": list(eval_row.get("boundary_known") or []),
                                  "filename": filename}))
        pairs = [(a, b) for a, b, _ in triples]
        by_stratum = defaultdict(list)
        by_type = defaultdict(list)
        for a, b, m in triples:
            by_stratum[m["source_stratum"]].append((a, b))
            types = set(m["event_types_before"])
            if types == {"major"}:
                by_type["major_only"].append((a, b))
            elif types == {"minor"}:
                by_type["minor_only"].append((a, b))
            elif types == {"major", "minor"}:
                by_type["mixed_minor_and_major"].append((a, b))
        strata = {key: {"n": len(value), "deltas": {f: mean_delta(value, f) for f in FIELDS}}
                  for key, value in sorted(by_stratum.items())}
        strata["event_bearing"] = {"n": sum(len(v) for k, v in by_stratum.items() if k != "no_event"),
                                    "deltas": {f: mean_delta([(a, b) for a, b, m in triples if m["source_stratum"] != "no_event"], f)
                                               for f in FIELDS}}
        out[str(seed)] = {"n": len(pairs), "missing_vs_existing_seed_11": 0,
                          "deltas": {f: mean_delta(pairs, f) for f in FIELDS},
                          "localization": localization_delta(triples, "baseline_seeds", position_metadata),
                          "strata": strata,
                          "type_swap_strata": {key: {"n": len(value), "deltas": {f: mean_delta(value, f) for f in FIELDS}}
                                               for key, value in sorted(by_type.items())}}
    return out


def contract_summary(result: dict[str, Any], label: str) -> dict[str, Any]:
    contract = result.get("contract") or {}
    checkpoint = contract.get("checkpoint") or {}
    boundary = contract.get("boundary") or {}
    digest = checkpoint.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise RuntimeError(f"{label} has no verified checkpoint SHA-256")
    if checkpoint.get("weights") != "ema":
        raise RuntimeError(f"{label} is not an EMA generation: weights={checkpoint.get('weights')!r}")
    if boundary.get("mode") != "typed" or not boundary.get("receipt_sha256"):
        raise RuntimeError(f"{label} does not carry the typed-boundary contract")
    config = result.get("effective_config") or {}
    required = ("cfg", "temp", "eos_threshold", "eos_countdown", "max_frames", "voice_sec", "n_steps")
    missing = [key for key in required if config.get(key) is None]
    if missing:
        raise RuntimeError(f"{label} is missing decoder contract fields: {missing}")
    return {"checkpoint_sha256": digest, "boundary_receipt_sha256": boundary["receipt_sha256"],
            "effective_config": config}


def validate_matched_contract(base_result: dict[str, Any], arm_result: dict[str, Any], label: str) -> dict[str, Any]:
    base = contract_summary(base_result, "baseline")
    arm = contract_summary(arm_result, label)
    if arm["checkpoint_sha256"] != base["checkpoint_sha256"]:
        raise RuntimeError(f"checkpoint mismatch for {label}: {base['checkpoint_sha256']} != {arm['checkpoint_sha256']}")
    if arm["boundary_receipt_sha256"] != base["boundary_receipt_sha256"]:
        raise RuntimeError(f"boundary receipt mismatch for {label}")
    for key in ("cfg", "temp", "eos_threshold", "eos_countdown", "max_frames", "voice_sec", "n_steps", "lang_modes"):
        if arm["effective_config"].get(key) != base["effective_config"].get(key):
            raise RuntimeError(f"decoder config mismatch for {label}: {key}")
    return arm


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--arm", action="append", default=[], help="name=run_dir")
    ap.add_argument("--metadata", action="append", default=[], help="name=metadata.jsonl")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--stit-root", type=Path, default=None)
    args = ap.parse_args(argv)
    arm_specs = {}
    for value in args.arm:
        name, path = spec(value)
        if name in arm_specs:
            raise SystemExit(f"duplicate arm {name}")
        if name not in ALLOWED_ARMS:
            raise SystemExit(f"unsupported arm name {name!r}; use one of {sorted(ALLOWED_ARMS)}")
        arm_specs[name] = path
    metadata = {}
    for value in args.metadata:
        name, path = spec(value)
        if name in metadata:
            raise SystemExit(f"duplicate metadata name {name}")
        if name not in ALLOWED_ARMS - {"baseline_seeds"}:
            raise SystemExit(f"unsupported metadata name {name!r}")
        metadata[name] = path
    if not arm_specs:
        raise SystemExit("at least one arm is required")
    if args.out.exists():
        raise FileExistsError(args.out)
    for name in arm_specs:
        if name != "baseline_seeds" and name not in metadata:
            raise SystemExit(f"metadata is required for counterfactual arm {name}")
    unknown_metadata = set(metadata) - (set(arm_specs) - {"baseline_seeds"})
    if unknown_metadata:
        raise SystemExit(f"metadata supplied without an arm: {sorted(unknown_metadata)}")
    baseline, _, base_result = audio_records(args.baseline)
    baseline_contract = contract_summary(base_result, "baseline")
    stit_root = args.stit_root or (args.out.parent / "stit")
    stit = {"baseline": run_stit("baseline", args.baseline, stit_root)}
    position_metadata = sidecar(metadata["shifted_position"]) if "shifted_position" in metadata else None
    summaries = {}
    counterfactual_records = {}
    control_failures = []
    for name, run_dir in arm_specs.items():
        records, _, result = audio_records(run_dir)
        validate_matched_contract(base_result, result, name)
        stit[name] = run_stit(name, run_dir, stit_root)
        if name == "baseline_seeds":
            summaries[name] = {"kind": "seed_variation", "by_seed_vs_existing_seed_11": seed_variation(records, baseline, position_metadata),
                               "generation_health": {
                                   "evaluator_empty_frames": sum(int(x["record"].get("frames", 0)) <= 0 for x in records.values()),
                                   "local_rms_energy_empty": sum(not bool(x["metric"].get("valid")) for x in records.values()),
                                   "hit_max_frames": sum(bool(x["record"].get("hit_max_frames")) for x in records.values()),
                               }}
        else:
            summary = pair_summary(name, records, baseline, metadata[name],
                                   position_metadata if name == "type_swap" else None)
            summaries[name] = summary
            counterfactual_records[name] = records
            if not summary["sample_identity_control_pass"]:
                control_failures.append(name)
    if {"unknown_boundary", "null_known_true"}.issubset(counterfactual_records):
        summaries["unknown_boundary_minus_null_known_true"] = direct_unknown_known_summary(
            counterfactual_records["unknown_boundary"], counterfactual_records["null_known_true"],
            metadata["unknown_boundary"])
    status = "CONTROL_IDENTITY_FAILED" if control_failures else "EXPLORATORY_COMPLETE"
    result = {"schema": "upb-prosody-causal-readout/3", "status": status,
              "instrument": {"pause": "20ms RMS > max*0.05", "localized_to": "active speech span",
                             "localization_tolerance_active_fraction": 0.15, "pause_threshold_s": 0.16,
                             "calibrated_vad": False, "word_alignment": False},
              "baseline": {"name": "A1-ema-seed11", "result_sha256": sha256(args.baseline / "results.json"),
                           "checkpoint_sha256": baseline_contract["checkpoint_sha256"]},
              "control_failures": control_failures, "stit": stit, "pairs": summaries}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "arms": sorted(summaries), "out": str(args.out)}, indent=2))
    return 0 if result["status"] == "EXPLORATORY_COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
