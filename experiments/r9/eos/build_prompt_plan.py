#!/usr/bin/env python3
"""Voice-prompt intervention on stopping: derived prompt recordings and the crossed manifest (inference only).

Finding to test causally (factorial stage S1): caps follow the voice prompt, ordered by its level; the capping
prompts are about 15 dB quieter and start with about a second of silence. Level, leading silence, speaker and
channel are confounded there. Here the SAME prompt recording is changed in one property at a time, with text,
speaker, noise streams and settings fixed:

  difficult prompts (capped 12 of 12 in the hostile stream):  orig | gain +15 dB | lead trimmed | level normalised |
                                                               trimmed and normalised           (rescue direction)
  easy prompts (capped 0 of 12):                               orig | gain -15 dB                (failure induction)

"lead trimmed" removes the silence before the first active run (0.05 s kept), no gain. "level normalised" applies
one gain so that the ACTIVE-speech RMS equals the median active-speech RMS of the easy prompts, no trimming; the
gain is reduced if the peak would exceed -1 dBFS and the effective gain is recorded. Active frames: 20 ms frames
above max(10th percentile + 10 dB, 99th percentile - 30 dB). The serving loop does no level normalisation of its
own: it takes the mono mix, resamples to 24 kHz and encodes the first 5 s; the statistics below are computed on
those first 5 s of each derived file, and the recording loop logs the latents Mimi returns for every prompt.

Texts are items that are not prompt donors, so no row is prompted by its own recording.
usage: build_prompt_plan.py FACTORIAL_DESIGN.json PANEL OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

design = json.loads(Path(sys.argv[1]).read_text())
panel = {}
for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        panel[r["filename"]] = r
out = Path(sys.argv[3])
(out / "prompts").mkdir(parents=True, exist_ok=True)
lab = {k: v["item"] for k, v in design["texts"].items()}
lab.update({f"I{i}": f for i, f in enumerate(design["independent_prompts"], 1)})
DIFFICULT, EASY, TEXTS = ["H1", "H3", "H4", "H5"], ["N1", "N3", "N5", "I1"], ["H2", "M1", "M2", "N2", "N4"]


def levels(x, sr):
    hop = int(0.02 * sr)
    n = len(x) // hop
    return 20 * np.log10(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9), hop


def stats(x, sr):
    """Statistics of what the encoder receives: the first 5 s of the mono signal (pure)."""
    x = x[: int(5.0 * sr)]
    e, hop = levels(x, sr)
    active = e > max(np.percentile(e, 10) + 10, np.percentile(e, 99) - 30)
    runs = [i for i in range(len(active) - 2) if active[i:i + 3].all()]
    lead = (runs[0] * hop / sr) if runs else None
    act = np.concatenate([x[i * hop:(i + 1) * hop] for i in np.nonzero(active)[0]]) if active.any() else x
    db = lambda v: round(float(20 * np.log10(np.sqrt((v ** 2).mean()) + 1e-9)), 2)  # noqa: E731
    return {"seconds_used": round(len(x) / sr, 3), "whole_rms_dbfs": db(x), "active_rms_dbfs": db(act),
            "peak_dbfs": round(float(20 * np.log10(np.abs(x).max() + 1e-9)), 2), "lead_s": lead,
            "active_share": round(float(active.mean()), 3), "clipped_samples": int((np.abs(x) >= 0.999).sum())}


def read(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x.mean(1), sr


base = {k: read(panel[lab[k]]["prompt_audio"]) for k in DIFFICULT + EASY}
target = float(np.median([stats(*base[k])["active_rms_dbfs"] for k in EASY]))
table, variants = [], {}


def emit(label, variant, x, sr, note):
    peak = float(np.abs(x).max())
    eff = 0.0
    if variant != "orig" and peak > 10 ** (-1 / 20):   # never clip a changed prompt: back off to -1 dBFS and say so
        eff = 20 * np.log10(10 ** (-1 / 20) / peak)
        x = x * 10 ** (eff / 20)
    path = out / "prompts" / f"{label}-{variant}.wav"
    sf.write(path, x, sr, subtype="PCM_16")
    y, _ = read(path)
    table.append({"prompt": label, "variant": variant, "group": "difficult" if label in DIFFICULT else "easy",
                  "source": panel[lab[label]]["prompt_audio"], "file": str(path), "note": note,
                  "backoff_db": round(eff, 2), **stats(y, sr)})
    variants[(label, variant)] = str(path)


for k in DIFFICULT + EASY:
    x, sr = base[k]
    s0 = stats(x, sr)
    emit(k, "orig", x, sr, "unchanged samples, rewritten as 16-bit PCM")
    if k in EASY:
        emit(k, "gain-15", x * 10 ** (-15 / 20), sr, "gain -15 dB")
        continue
    emit(k, "gain+15", x * 10 ** (15 / 20), sr, "gain +15 dB")
    cut = max(0, int(((s0["lead_s"] or 0.0) - 0.05) * sr))
    emit(k, "trim", x[cut:], sr, f"first {cut / sr:.2f} s removed, no gain")
    g = target - s0["active_rms_dbfs"]
    emit(k, "norm", x * 10 ** (g / 20), sr, f"gain {g:+.2f} dB to active-speech RMS {target:.2f} dBFS, no trimming")
    emit(k, "trim+norm", x[cut:] * 10 ** (g / 20), sr, f"first {cut / sr:.2f} s removed and gain {g:+.2f} dB")
rows = []
for t in TEXTS:
    row = {k: v for k, v in panel[lab[t]].items() if k not in ("self_prompt", "split", "prompt_audio")}
    for (plabel, variant), path in variants.items():
        rows.append({**row, "filename": f"{t}__P{plabel}-{variant}", "text_label": t, "prompt_label": plabel,
                     "prompt_variant": variant, "prompt_group": "difficult" if plabel in DIFFICULT else "easy",
                     "prompt_audio": path, "prompt_speaker": panel[lab[plabel]]["speaker"]})
(out / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
(out / "prompt_table.json").write_text(json.dumps({"target_active_rms_dbfs": target, "labels": lab, "texts": TEXTS,
                                                   "prompts": table}, ensure_ascii=False, indent=1) + "\n")
for r in table:
    print(r["prompt"], r["variant"], "whole", r["whole_rms_dbfs"], "active", r["active_rms_dbfs"], "peak", r["peak_dbfs"],
          "lead", r["lead_s"], "clip", r["clipped_samples"], "backoff", r["backoff_db"], "|", r["note"])
print(json.dumps({"rows": len(rows), "prompt_variants": len(variants), "texts": len(TEXTS)}))
