#!/usr/bin/env python3
"""Neon #15 Q3-3: frames-per-phone / speech-rate split of EOS classes.

For valid labelled items joined to traces (same join as
eos_cpu_analyses.py), per arm and PV/PT group: class (eos_replay,
shift 0) vs speech rate (ref phones / last_phone_end_s), tail
(energy_end_s - last_phone_end_s), and the non_speech_tail flag.
Phone counts are IPA characters minus stress marks (digraphs count
as their characters consistently across arms).
"""
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "r9" / "next"))
from eos_replay import classify, replay  # noqa: E402

DATA = Path(__file__).parent / "data"


def n_phones(ipa):
    return sum(1 for ch in ipa if ch not in " ˈˌ")


def load(arm):
    items = [json.loads(l) for l in open(DATA / arm / "items.jsonl")]
    traces = {}
    for reg in ("pv11", "pt11"):
        for l in open(DATA / arm / f"{reg}_traces.jsonl"):
            t = json.loads(l)
            traces[f"{t['condition']}|{t['filename']}|{t['seed']}"] = t["eos"]
    manifest = {}
    for reg in ("pv11", "pt11"):
        for l in open(DATA / arm / f"{reg}_manifest.jsonl"):
            m = json.loads(l)
            manifest[m["filename"]] = m
    out = []
    for it in items:
        if it.get("reject"):
            continue
        lg = traces.get(it["id"])
        fn = it["id"].split("|")[1]
        man = manifest.get(fn)
        if lg is None or man is None or not it.get("last_phone_end_s"):
            continue
        r = replay({**it, "logits": lg}, -1.0, 1, 0.0)
        if r["status"] != "ok":
            continue
        cls = classify(r["frames"], r["fired"], it["end_min"], it["end_max"])
        npn = n_phones(man["ipa"])
        out.append({**it, "cls": cls, "n_phones": npn,
                    "rate": npn / it["last_phone_end_s"],
                    "tail_s": (it.get("energy_end_s") or it["last_phone_end_s"]) - it["last_phone_end_s"],
                    "fpp": it["last_phone_end_s"] * 12.5 / npn})
    return out


def med(rows, key):
    return round(statistics.median([r[key] for r in rows]), 3) if rows else None


def main():
    res = {}
    for arm in (sys.argv[1].split(",") if len(sys.argv) > 1 else ("PAR", "A1", "A2")):
        rows = load(arm)
        for grp, sel in (("PV", lambda r: r["language"] != "pt"), ("PT", lambda r: r["language"] == "pt")):
            sub = [r for r in rows if sel(r)]
            by = {}
            for cls in ("late", "good", "early", "never"):
                g = [r for r in sub if r["cls"] == cls]
                if g:
                    by[cls] = {"n": len(g), "median_rate_ph_s": med(g, "rate"),
                               "median_fpp": med(g, "fpp"), "median_tail_s": med(g, "tail_s"),
                               "nonspeech_tail_share": round(sum(1 for r in g if r.get("non_speech_tail")) / len(g), 3)}
            res[f"{arm}/{grp}"] = by
            print(f"{arm}/{grp}:", json.dumps(by))
    json.dump(res, open(Path(__file__).parent / "q33_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
