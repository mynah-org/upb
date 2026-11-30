#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf

from neon_upb.acoustic_eval import active_duration_metrics, evaluate_acoustic_cue  # noqa: E402

run_dir = Path(sys.argv[1])
payload = json.loads((run_dir / "results_recovered.json").read_text())
by_key = {}
records = []
for row in payload["records"]:
    wav, sr = sf.read(run_dir / row["file"], dtype="float32")
    cue = evaluate_acoustic_cue("trill_modulation", wav, sr=sr)
    duration = active_duration_metrics(wav, sr=sr)
    item = {**row, "whole_utterance_cue": cue, "duration": duration}
    records.append(item)
    by_key[(row["voice"], row["seed"], row["case_id"])] = item
pairs = []
for tap_id, trill_id in (("tap_a", "trill_a"), ("tap_e", "trill_e")):
    for voice in sorted({r["voice"] for r in records}):
        for seed in sorted({r["seed"] for r in records}):
            tap = by_key[(voice, seed, tap_id)]
            trill = by_key[(voice, seed, trill_id)]
            pairs.append({
                "voice": voice, "seed": seed, "tap_case": tap_id, "trill_case": trill_id,
                "cue_delta": trill["whole_utterance_cue"]["score"] - tap["whole_utterance_cue"]["score"],
                "duration_delta_s": trill["duration"]["active_s"] - tap["duration"]["active_s"],
            })
out = {
    "status": "MEASURED_EXPLORATORY",
    "source": str(run_dir / "results_recovered.json"),
    "records": records,
    "paired_trill_minus_tap": pairs,
    "interpretation": "Whole-utterance class-blind cue only; no target localization, free recognition or listening. Use as an artifact audit, not promotion evidence.",
}
(run_dir / "acoustic_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"status": out["status"], "pairs": len(pairs), "cue_deltas": [round(x["cue_delta"], 4) for x in pairs]}, ensure_ascii=False))
