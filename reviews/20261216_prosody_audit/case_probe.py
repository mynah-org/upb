#!/usr/bin/env python3
"""Deep probe of candidate long items in one gen dir (worker CPU via cpu.sh).
Usage: case_probe.py GEN_DIR OUTFILE
For items with trail_s_est>3 (recomputed) or total>14s: per-second RMS dBFS,
EOS logit stats after energy speech end, recognition hyp vs expected IPA tail.
Read-only on audio; writes one JSON.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main():
    gen = Path(sys.argv[1]); out = Path(sys.argv[2])
    sys.path.insert(0, sys.argv[3] if len(sys.argv) > 3 else "/home/gabriele/upb-runtime/stit/8b9631f/src")
    import soundfile as sf
    from stit import speech_bounds as sb

    results = json.loads((gen / "results.json").read_text(encoding="utf-8"))
    traces = {}
    tp = gen / "eos_traces.jsonl"
    if tp.is_file():
        for line in tp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = json.loads(line); traces[(t["filename"], t["seed"])] = t.get("eos") or []
    recog = {}
    rp = gen.parent / f"{gen.parent.name}_preserve" / "recognition.json"
    if rp.is_file():
        rd = json.loads(rp.read_text(encoding="utf-8"))
        items = rd if isinstance(rd, list) else rd.get("items") or rd.get("records") or []
        for it in items if isinstance(items, list) else []:
            recog[str(it.get("file") or it.get("filename") or it.get("item") or "")] = it

    wanted = []
    for rec in results.get("records") or []:
        if (rec.get("duration_s") or 0) > 14 or rec.get("hit_max_frames"):
            wanted.append(rec)
    report = []
    for rec in wanted:
        wav = gen / rec["wav_file"]
        x, sr = sf.read(str(wav), dtype="float64", always_2d=True)
        mono = x.mean(axis=1)
        b = sb.measure(mono, sr)
        # per-second RMS
        per_sec = []
        for s in range(int(np.ceil(len(mono) / sr))):
            seg = mono[int(s * sr):int((s + 1) * sr)]
            per_sec.append(round(float(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)), 1) if len(seg) else None)
        tr = traces.get((rec["filename"], rec["seed"])) or []
        end_frame = int(round((b["speech_end_s_est"] or 0) / 0.08)) if b.get("speech_end_s_est") else None
        after = tr[end_frame:] if end_frame is not None and tr else []
        row = {"filename": rec["filename"], "language": rec["language"], "seed": rec["seed"],
               "frames": rec.get("frames"), "hit_max_frames": rec.get("hit_max_frames"),
               "duration_s": rec.get("duration_s"), "sb": b,
               "per_second_rms_dbfs": per_sec,
               "eos_after_energy_end": {
                   "n": len(after), "max": round(max(after), 3) if after else None,
                   "frac_above_minus4": round(float(np.mean(np.asarray(after) > -4.0)), 3) if after else None,
                   "frac_above_minus2": round(float(np.mean(np.asarray(after) > -2.0)), 3) if after else None,
                   "last5": [round(v, 2) for v in tr[-5:]]},
               "eos_first20": [round(v, 2) for v in tr[:20]]}
        for key in (rec.get("wav_file"), rec.get("filename")):
            if key and str(key) in recog:
                it = recog[str(key)]
                row["recognition"] = {"per": it.get("per"),
                                      "hyp": (it.get("hyp") or "")[:300],
                                      "expected_phones_tail": (rec.get("ipa") or "")[-40:]}
                break
        report.append(row)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("wrote", out, "items", len(report))


if __name__ == "__main__":
    main()
