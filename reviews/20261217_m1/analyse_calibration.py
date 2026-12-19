#!/usr/bin/env python3
"""Analyse boundary_gaps calibration outputs (reference words[] vs forced CTC vs proxy).

Pure stdlib. Usage:
  analyse_calibration.py --en-ref cal_en_reference.json --fr-ref cal_fr_reference.json \
      --forced cal_forced.json --proxy cal_proxy.json --outdir OUTDIR

Paired gaps: per item, reference gap i (after word i) paired with forced gap i only
when both sides measured and prev/next word strings match exactly. Bias = forced -
words (same index). Reports per language and overall: n paired gaps, mean/median/sd
bias, word-duration bias (forced - words), B-class confusion (words rows x forced
cols), agreement before/after per-language mean-offset correction (and median
correction), coverage/failures. Proxy: per item total internal gap time (sum of
proxy gaps >= 0.04 s) vs reference/forced sums over paired gaps; speech-span length
comparison. Writes calibration_summary.json, paired_gaps.csv, calibration_tables.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

CLASSES = ["B0", "B1", "B2"]


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def classify(g):
    g = round(max(0.0, float(g)), 4)
    return "B0" if g < 0.10 else ("B1" if g < 0.30 else "B2")


def stats(vals):
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "mean": round(statistics.mean(vals), 4),
            "median": round(statistics.median(vals), 4),
            "sd": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            "min": round(min(vals), 4), "max": round(max(vals), 4),
            "p25": round(sorted(vals)[len(vals) // 4], 4),
            "p75": round(sorted(vals)[(3 * len(vals)) // 4], 4)}


def confusion(pairs, key_forced=lambda g, b: g["class"]):
    m = {r: {c: 0 for c in CLASSES} for r in CLASSES}
    for w_gap, f_gap, bias in pairs:
        m[w_gap["class"]][key_forced(f_gap, bias)] += 1
    return m


def agreement(m):
    tot = sum(sum(r.values()) for r in m.values())
    ok = sum(m[c][c] for c in CLASSES)
    return {"n": tot, "agree": ok, "pct": round(100 * ok / tot, 1) if tot else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--en-ref", required=True); ap.add_argument("--fr-ref", required=True)
    ap.add_argument("--forced", required=True); ap.add_argument("--proxy", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    refs = {}
    for lang, path in (("en", a.en_ref), ("fr", a.fr_ref)):
        for r in load(path)["items"]:
            refs[r["filename"]] = (lang, r)
    forced = {r["filename"]: r for r in load(a.forced)["items"]}
    proxy = {r["filename"]: r for r in load(a.proxy)["items"]}

    paired = []       # (lang, filename, index, words_gap, forced_gap, words_class, forced_class)
    dur_diffs = {"en": [], "fr": []}
    per_item = []
    failures = []
    for fn, (lang, ref) in sorted(refs.items()):
        fo = forced.get(fn, {})
        pr = proxy.get(fn, {})
        row = {"filename": fn, "language": lang,
               "ref_status": ref.get("status"), "ref_reason": ref.get("reason"),
               "forced_status": fo.get("status"), "forced_reason": fo.get("reason"),
               "forced_coverage": fo.get("coverage"),
               "proxy_status": pr.get("status"), "proxy_reason": pr.get("reason")}
        if ref.get("status") != "measured" or fo.get("status") != "measured":
            failures.append(row)
            per_item.append(row)
            continue
        ref_gaps = {g["index"]: g for g in ref["gaps"]}
        fo_gaps = {g["index"]: g for g in fo["gaps"]}
        # word-duration comparison by word string+order
        ref_words = ref["words"]; fo_words = fo["words"]
        if len(ref_words) == len(fo_words) and all(rw["word"] == fw["word"] for rw, fw in zip(ref_words, fo_words)):
            for rw, fw in zip(ref_words, fo_words):
                if rw["dur_s"] is not None and fw["dur_s"] is not None:
                    dur_diffs[lang].append(round(fw["dur_s"] - rw["dur_s"], 4))
        n_pairs = 0
        for i in sorted(set(ref_gaps) & set(fo_gaps)):
            wg, fg = ref_gaps[i], fo_gaps[i]
            if wg["prev_word"] == fg["prev_word"] and wg["next_word"] == fg["next_word"]:
                paired.append((lang, fn, i, wg["gap_s"], fg["gap_s"], wg["class"], fg["class"]))
                n_pairs += 1
        row["n_paired_gaps"] = n_pairs
        row["n_ref_gaps"] = len(ref["gaps"]); row["n_forced_gaps"] = len(fo["gaps"])
        # proxy aggregates
        pgaps = pr.get("gaps") or []
        row["proxy_n_gaps"] = len(pgaps)
        row["proxy_total_internal_gap_s"] = round(sum(g["gap_s"] for g in pgaps), 4)
        row["ref_total_gap_s_all"] = round(sum(g["gap_s"] for g in ref["gaps"]), 4)
        row["forced_total_gap_s_all"] = round(sum(g["gap_s"] for g in fo["gaps"]), 4)
        span = pr.get("speech_span_s")
        if span:
            row["proxy_speech_span_len_s"] = round(span[1] - span[0], 4)
        if ref_words and ref_words[0]["start_s"] is not None and ref_words[-1]["end_s"] is not None:
            row["ref_speech_span_len_s"] = round(ref_words[-1]["end_s"] - ref_words[0]["start_s"], 4)
        per_item.append(row)

    def group(lang):
        ps = [p for p in paired if lang is None or p[0] == lang]
        bias = [round(p[4] - p[3], 4) for p in ps]
        pairs = [({"gap_s": p[3], "class": p[5]}, {"gap_s": p[4], "class": p[6]}, 0) for p in ps]
        m = confusion(pairs)
        res = {"bias_forced_minus_words": stats(bias),
               "confusion_words_rows_x_forced_cols": m,
               "agreement_raw": agreement(m)}
        for name, off in (("mean", statistics.mean(bias) if bias else 0.0),
                          ("median", statistics.median(bias) if bias else 0.0)):
            mc = confusion(pairs, key_forced=lambda g, b, off=off: classify(g["gap_s"] - off))
            res[f"agreement_after_{name}_offset_{round(off,4)}"] = agreement(mc)
            res[f"confusion_corrected_{name}"] = mc
        return res

    summary = {
        "n_items": len(refs),
        "n_paired_gaps_total": len(paired),
        "by_language": {lang: group(lang) for lang in ("en", "fr")},
        "overall": group(None),
        "word_duration_bias_forced_minus_words": {lang: stats(v) for lang, v in dur_diffs.items()},
        "forced_coverage": {fn: forced.get(fn, {}).get("coverage") for fn in sorted(refs)},
        "failures_not_paired": failures,
        "per_item": per_item,
    }
    (out / "calibration_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "paired_gaps.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["language", "filename", "gap_index", "words_gap_s", "forced_gap_s",
                    "bias_forced_minus_words_s", "words_class", "forced_class"])
        for p in paired:
            w.writerow([p[0], p[1], p[2], p[3], p[4], round(p[4] - p[3], 4), p[5], p[6]])

    # markdown tables
    L = []
    L.append("## Calibration tables (generated by analyse_calibration.py)\n")
    for lang in ("en", "fr", "overall"):
        g = summary["overall"] if lang == "overall" else summary["by_language"][lang]
        b = g["bias_forced_minus_words"]
        L.append(f"### {lang}: bias (forced CTC gap - data_N words gap)\n")
        L.append(f"- paired gaps n={b.get('n')}, mean {b.get('mean')} s, median {b.get('median')} s, "
                 f"sd {b.get('sd')} s, p25 {b.get('p25')}, p75 {b.get('p75')}, range [{b.get('min')}, {b.get('max')}]")
        wd = summary["word_duration_bias_forced_minus_words"].get(lang)
        if wd and wd.get("n"):
            L.append(f"- word-duration bias (forced - words): n={wd['n']}, mean {wd['mean']} s, median {wd['median']} s, sd {wd['sd']} s")
        L.append("\nConfusion (rows = words[] B-class, cols = forced B-class), raw:")
        L.append("| words\\forced | B0 | B1 | B2 |")
        for r in CLASSES:
            mm = g["confusion_words_rows_x_forced_cols"][r]
            L.append(f"| {r} | {mm['B0']} | {mm['B1']} | {mm['B2']} |")
        for k in g:
            if k.startswith("agreement_after"):
                L.append(f"- {k}: {g[k]}")
        L.append(f"- agreement_raw: {g['agreement_raw']}\n")
    L.append("### Coverage / failures\n")
    cov = [v for v in summary["forced_coverage"].values() if v is not None]
    L.append(f"- forced items with coverage recorded: {len(cov)}/{len(refs)}; "
             f"coverage<0.95 items: {sum(1 for v in cov if v < 0.95)}")
    for f in failures:
        L.append(f"- {f['filename']} ({f['language']}): ref={f['ref_status']}/{f['ref_reason']} "
                 f"forced={f['forced_status']}/{f['forced_reason']} coverage={f['forced_coverage']} "
                 f"proxy={f['proxy_status']}/{f['proxy_reason']}")
    L.append("\n### Proxy vs reference/forced (per item internal gap totals, s)\n")
    L.append("| lang | filename | ref total | forced total | proxy total | ref span len | proxy span len |")
    L.append("|---|---|---|---|---|---|---|")
    for r in per_item:
        if "proxy_total_internal_gap_s" in r:
            L.append(f"| {r['language']} | {r['filename']} | {r.get('ref_total_gap_s_all')} | "
                     f"{r.get('forced_total_gap_s_all')} | {r.get('proxy_total_internal_gap_s')} | "
                     f"{r.get('ref_speech_span_len_s')} | {r.get('proxy_speech_span_len_s')} |")
    # edge-band agreement, outliers, B2 precision/recall vs words, proxy ratios
    def near_edge(g, band):
        return abs(g - 0.10) < band or abs(g - 0.30) < band

    L.append("\n### Edge-band agreement and outliers\n")
    for lang in ("en", "fr"):
        ps = [p for p in paired if p[0] == lang]
        for band in (0.02, 0.05):
            core = [p for p in ps if not near_edge(p[3], band)]
            agree = sum(1 for p in core if p[5] == p[6])
            L.append(f"- {lang} excluding words-gaps within ±{band}s of a B-edge (0.10/0.30): "
                     f"n={len(core)}, agreement {agree}/{len(core)} = {round(100*agree/len(core),1) if core else None}%")
        big = [p for p in ps if abs(p[4] - p[3]) > 0.30]
        med = [p for p in ps if abs(p[4] - p[3]) > 0.20]
        L.append(f"- {lang} |bias|>0.20s: {len(med)}/{len(ps)}; |bias|>0.30s: {len(big)}/{len(ps)} "
                 f"(worst: {sorted(big, key=lambda p: -abs(p[4]-p[3]))[:3]})")
        tp = sum(1 for p in ps if p[5] == "B2" and p[6] == "B2")
        fn_ = sum(1 for p in ps if p[5] == "B2" and p[6] != "B2")
        fp = sum(1 for p in ps if p[5] != "B2" and p[6] == "B2")
        L.append(f"- {lang} B2 vs words: recall {tp}/{tp+fn_}, precision {tp}/{tp+fp}")
    ratios = {"en": [], "fr": []}
    for r in per_item:
        if r.get("proxy_total_internal_gap_s") is not None and r.get("ref_total_gap_s_all"):
            ratios[r["language"]].append(r["proxy_total_internal_gap_s"] / r["ref_total_gap_s_all"])
    for lang, v in ratios.items():
        if v:
            L.append(f"- {lang} proxy/ref total-internal-gap ratio: mean {round(statistics.mean(v),3)}, "
                     f"median {round(statistics.median(v),3)}, n={len(v)}")
    covs = [v for v in summary["forced_coverage"].values() if v is not None]
    L.append(f"- forced coverage over 30 items: min {min(covs) if covs else None}, "
             f"all>=0.95: {all(v >= 0.95 for v in covs)}")
    (out / "calibration_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps({"paired": len(paired), "failures": len(failures),
                      "en_bias_mean": summary["by_language"]["en"]["bias_forced_minus_words"].get("mean"),
                      "fr_bias_mean": summary["by_language"]["fr"]["bias_forced_minus_words"].get("mean")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
