"""12.5 fps feasibility accounting on local words[] subsets (Mac, pure python).

Per row: phoneme count (STIT pin expected_phones), CTC min frames at 12.5 fps
(duration x 12.5) with blank-required repeat adjustment, syllable-nucleus
count, word-boundary quantization error vs the 80 ms grid, internal pause
distribution, dedup and provenance. Mirrors the Pocket Duplex W303
CTC-infeasibility accounting (FLEURS-IT BPE 6.9% infeasible) for UPB phoneme
units at Mimi frame rate.

usage: fps_accounting.py STIT_SRC OUT_JSON FILE.jsonl [FILE...]
"""
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(sys.argv[1]))
from stit.ctc_tail import expected_phones  # noqa: E402
from stit.nuclei import vowel_indices  # noqa: E402

FPS = 12.5
out_path = sys.argv[2]
files = sys.argv[3:]

per_file = {}
all_rows = []
for path in files:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    stats = {"n": len(rows), "dup_path": 0, "dup_all": 0}
    seen_path, seen_all = set(), set()
    lang_stats = defaultdict(lambda: {"n": 0, "infeasible": 0, "margins": []})
    margins, quant_err, gaps = [], [], []
    phones_hist = Counter()
    infeasible_words = 0
    for r in rows:
        key_all = (str(r.get("path") or r.get("audio") or ""),
                   str(r.get("transcript") or r.get("ipa") or ""),
                   str(r.get("duration")))
        if key_all in seen_all:
            stats["dup_all"] += 1
            continue
        seen_all.add(key_all)
        pth = str(r.get("path") or "")
        if pth in seen_path:
            stats["dup_path"] += 1
        seen_path.add(pth)
        parts = pth.split("/")
        lang = parts[parts.index("data") + 1] if "data" in parts else "?"
        text = str(r.get("transcript") or r.get("ipa") or "")
        phones = [p for w in text.split() for p in expected_phones(w)]
        phones_hist.update(phones)
        dur = float(r.get("duration") or 0)
        frames = dur * FPS
        repeats = sum(1 for a, b in zip(phones, phones[1:]) if a == b)
        min_frames = len(phones) + repeats
        margin = frames - min_frames
        margins.append(margin)
        ls = lang_stats[lang]
        ls["n"] += 1
        ls["margins"].append(margin)
        if margin < 0:
            ls["infeasible"] += 1
            infeasible_words += 1
        words = r.get("words") or []
        for w in words:
            for t in (w.get("start"), w.get("end")):
                if t is None:
                    continue
                frac = (float(t) * FPS) % 1.0
                quant_err.append(min(frac, 1 - frac) / FPS * 1000.0)  # ms to grid
        for a, b in zip(words, words[1:]):
            if a.get("end") is not None and b.get("start") is not None:
                gaps.append(float(b["start"]) - float(a["end"]))
        all_rows.append({"lang": lang, "n_phones": len(phones),
                         "nuclei": len(vowel_indices(phones)),
                         "frames": frames,
                         "margin": margin, "file": os.path.basename(path)})
    stats["infeasible"] = infeasible_words
    stats["margin_med"] = statistics.median(margins) if margins else None
    stats["margin_p5"] = sorted(margins)[len(margins) // 20] if margins else None
    stats["quant_err_ms_med"] = statistics.median(quant_err) if quant_err else None
    stats["quant_err_ms_p90"] = sorted(quant_err)[int(0.9 * len(quant_err))] if quant_err else None
    stats["gap_med_s"] = statistics.median(gaps) if gaps else None
    stats["gap_ge200ms_frac"] = (sum(1 for g in gaps if g >= 0.2) / len(gaps)) if gaps else None
    stats["gap_ge400ms_frac"] = (sum(1 for g in gaps if g >= 0.4) / len(gaps)) if gaps else None
    stats["by_lang"] = {k: {"n": v["n"], "infeasible": v["infeasible"],
                            "infeasible_frac": v["infeasible"] / max(v["n"], 1),
                            "margin_med": statistics.median(v["margins"])}
                        for k, v in sorted(lang_stats.items())}
    stats["phone_inventory_n"] = len(phones_hist)
    stats["top_phones"] = phones_hist.most_common(8)
    # syllabic feasibility vs the true frame count (correction 2026-12-24,
    # Neon IND review): raw count nuclei > frames, and single-undifferentiated-
    # nucleus-token CTC feasibility 2*nuclei-1 > frames. The earlier form
    # compared against margin+n_phones = frames - phone_repeats, which is
    # neither frames nor the nucleus repeat count.
    stats["nuclei_gt_frames"] = sum(1 for r in all_rows
                                    if r["file"] == os.path.basename(path)
                                    and r["nuclei"] > r["frames"])
    stats["nuclei_ctc1_infeasible"] = sum(1 for r in all_rows
                                          if r["file"] == os.path.basename(path)
                                          and (2 * r["nuclei"] - 1) > r["frames"])
    per_file[path] = stats

res = {"fps": FPS, "files": per_file,
       "rows_total": len(all_rows)}
json.dump(res, open(out_path, "w"), indent=1)
for f, s in per_file.items():
    print(f"{os.path.basename(f)}: n={s['n']} dup_all={s['dup_all']} dup_path={s['dup_path']} "
          f"infeasible={s['infeasible']} ({s['infeasible']/max(s['n'],1):.2%}) "
          f"margin_med={s['margin_med']:.0f}f p5={s['margin_p5']:.0f}f "
          f"quant_med={s['quant_err_ms_med']:.1f}ms p90={s['quant_err_ms_p90']:.1f}ms "
          f"gap>=200ms={s['gap_ge200ms_frac']:.1%} >=400ms={s['gap_ge400ms_frac']:.1%}")
    for lang, ls in s["by_lang"].items():
        print(f"   {lang}: n={ls['n']} infeasible={ls['infeasible']} ({ls['infeasible_frac']:.2%}) margin_med={ls['margin_med']:.0f}")
print("DONE", out_path)
