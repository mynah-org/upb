#!/usr/bin/env python3
"""Exploratory waveform summaries; no feature is promoted as a trill detector."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks

ROOT = Path("/root/upb-remote/artifacts/u1_baseline")


def features(path: Path) -> dict:
    sr, x = wavfile.read(path)
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x /= max(1.0, np.max(np.abs(x)))
    frame = max(1, int(sr * 0.010))
    n = len(x) // frame
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-9) if n else np.array([])
    # A deliberately crude temporal summary, useful only for matched exploratory comparisons.
    threshold = max(0.01, float(np.percentile(rms, 20)) * 0.7) if rms.size else 0.01
    voiced = rms > threshold
    transitions = int(np.sum(voiced[1:] != voiced[:-1])) if voiced.size > 1 else 0
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))) * sr / 2) if len(x) > 1 else 0.0
    return {"samples": int(len(x)), "duration_s": len(x) / sr, "rms_mean": float(np.mean(rms)) if rms.size else 0.0, "rms_p10": float(np.percentile(rms, 10)) if rms.size else 0.0, "rms_p90": float(np.percentile(rms, 90)) if rms.size else 0.0, "voiced_transitions_10ms": transitions, "zero_crossings_per_s": zcr}


def main() -> None:
    result = json.loads((ROOT / "results.json").read_text())
    out = []
    for rec in result["records"]:
        if rec["status"] == "OK":
            rec = dict(rec)
            rec["exploratory_waveform"] = features(Path(rec["wav"]))
        out.append(rec)
    (ROOT / "waveform_features.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    # Matched pair aggregate: this exposes whether the direct IPA intervention is audible/structural,
    # but not whether it is linguistically correct.
    by = {(r["voice"], r["seed"], r["case_id"]): r for r in out if r["status"] == "OK"}
    pairs = [("carrier_trill", "carrier_tap"), ("initial_trill", "initial_tap"), ("perro_trill", "pero_tap")]
    summary = []
    for a, b in pairs:
        rows = []
        for (voice, seed, case), r in by.items():
            if case != a:
                continue
            q = by.get((voice, seed, b))
            if not q:
                continue
            fa, fb = r["exploratory_waveform"], q["exploratory_waveform"]
            rows.append({"voice": voice, "seed": seed, "duration_delta_s": fa["duration_s"] - fb["duration_s"], "transition_delta": fa["voiced_transitions_10ms"] - fb["voiced_transitions_10ms"], "zcr_delta": fa["zero_crossings_per_s"] - fb["zero_crossings_per_s"]})
        summary.append({"a": a, "b": b, "matched": rows})
    (ROOT / "matched_waveform_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
