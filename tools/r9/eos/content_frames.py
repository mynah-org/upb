#!/usr/bin/env python3
"""Content-completion frame of baseline generations, from two independent estimates that must agree.

(1) Recogniser: the expected phones aligned with an independent phone recogniser's transcript
    (`stit.continuation.content_end`); the content ends where the last phone of the best-matching prefix ends.
    Used only when the transcript is close enough to the reference and its end is not missing.
(2) Energy: `stit.speech_bounds` speech end (level-independent estimate).
VERIFIED when both exist and differ by at most `--agree` seconds; the frame is ceil(max(both) * rate) + margin.
Anything else is recorded as not verified with its reason and gets no frame: an intervention anchored on content
completion is not run on it. usage: content_frames.py STIT_SRC ITEMS.json PANEL RECOGNITION.jsonl WAV_DIR OUT.json
(recognition records: item = "<filename>__s<seed>")"""
import argparse
import json
import math
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
for k in ("stit_src", "items", "panel", "recognition", "wav_dir", "out"):
    ap.add_argument(k)
ap.add_argument("--streams", default="11,29"); ap.add_argument("--rate", type=float, default=12.5)
ap.add_argument("--agree", type=float, default=0.4); ap.add_argument("--margin", type=int, default=2)
a = ap.parse_args()
sys.path.insert(0, a.stit_src)
try:
    from stit import continuation, phonetics, speech_bounds  # noqa: E402
except ImportError as exc:
    # BLOCKED_ON_PIN: stit.continuation exists only on the unmerged research lineage
    # (dbc3e51); the pinned STIT (8b9631f, docs/PINS.md) does not contain it. Fail
    # closed with the reason instead of an import traceback. See STIT deep analysis §4 P0.
    raise SystemExit(
        "BLOCKED_ON_PIN: stit.continuation is absent from the pinned STIT "
        f"({a.stit_src}); it requires the merged STIT (pin-bump procedure, STIT analysis P2)"
    ) from exc

items = json.loads(Path(a.items).read_text())
ipa = {}
for line in Path(a.panel).read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        ipa[r["filename"]] = r["ipa"]
rec = {}
for line in Path(a.recognition).read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        rec[r["item"]] = r
strip = lambda ph: [p[:1] for p in ph]          # base letters only on both sides: the recogniser's modifiers differ
out, table = {}, []
for f in [x for g in items["items"].values() for x in g]:
    for s in a.streams.split(","):
        key, row = f"{f}__s{s}", {"item": f, "stream": int(s), "verified": False}
        z = rec.get(key)
        wav = Path(a.wav_dir) / f"upb_true_cfg2__{f}__s{s}.wav"
        if not z or not z.get("phones") or not wav.exists():
            row["reason"] = "no transcript or audio"
        else:
            ref = strip([p for w in ipa[f].split() for p in phonetics.segment(w)])
            hyp = strip(z["phones"])
            j, dist, deleted = continuation.content_end(ref, hyp)
            c = continuation.classify(ref, hyp)
            m = speech_bounds.measure_file(str(wav))
            row.update(content_error=round(dist / max(len(ref), 1), 3), final_missing=c["final_missing"], tail_phones=len(hyp) - j,
                       t_recogniser=(z["times"][j - 1][1] if j > 0 else None), t_energy=m.get("speech_end_s_est"),
                       duration=m.get("total_s"), baseline_frames=items["frames"][f].get(s))
            if row["content_error"] > 0.6 or (c["final_missing"] or 0) >= 0.5:
                row["reason"] = "transcript too far from the reference or its end missing"
            elif row["t_recogniser"] is None or row["t_energy"] is None:
                row["reason"] = "an estimate is missing"
            elif abs(row["t_recogniser"] - row["t_energy"]) > a.agree:
                row["reason"] = "the two estimates disagree"
            else:
                row["verified"] = True
                row["frame"] = int(math.ceil(max(row["t_recogniser"], row["t_energy"]) * a.rate)) + a.margin
                out.setdefault(f, {})[s] = row["frame"]
        table.append(row)
Path(a.out).write_text(json.dumps({"content": out, "table": table, "method": __doc__.split("usage:")[0].strip(),
                                   "agree_s": a.agree, "margin_frames": a.margin}, ensure_ascii=False, indent=1) + "\n")
n = sum(r["verified"] for r in table)
print(json.dumps({"pairs": len(table), "verified": n, "reasons": {k: sum(r.get("reason") == k for r in table) for k in {r.get("reason") for r in table if r.get("reason")}}}))
