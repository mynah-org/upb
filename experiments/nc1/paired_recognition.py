#!/usr/bin/env python3
"""Paired comparison of two recognition readouts of the SAME panel (the campaign's score_recognition.py output,
`recognition.json`): phone error rate per item and generations at the frame cap, per language, with STIT's paired
core (stit.paired.compare: units = sentences, the seeds of one sentence are one unit).

usage: paired_recognition.py OUT.json NAME=CANDIDATE.json:BASELINE.json [...] [--boot N=10000] [--condition C]
Per pair and language, and for all languages together ("ALL"): items, units, mean change of the per-sentence error
(candidate - baseline; positive = the candidate is worse) with an interval over sentences (percentile bootstrap
with at least 30 sentences, else the t interval), the sign test over sentences; the same for the binary "stopped
at the frame cap" with its counts on both sides (the sign test there is two-sided; the "verdict" field of the
STIT core is one-sided and is not used). Items present on one side only are counted. A readout with several
conditions needs --condition. No margin is declared: the output is evidence, the verdicts are the
pre-registration's (docs/SUPERVISED_TRACK.md sections 11 and 14.1). Exit 4 when a pair has no paired item for a
language (the output is still written).
STIT must be importable (PYTHONPATH=<stit>/src): there is no local copy of the statistic."""
import json
import os
import sys


def items_of(path, condition=None):
    """Load one readout's items; sets `items_of.last_uncalibrated` to THIS
    readout's invalid languages (per-readout, never cumulative across
    calls — bug F-4/S69-04-family: a leaked module-global set poisoned
    later pairs' ALL_CALIBRATED denominators)."""
    d = json.load(open(path, encoding="utf-8"))
    uncalibrated = set()
    # PARTIAL = the recogniser fails its own real-speech floor on SOME languages (the parent-language panel always
    # holds such languages): the readout is usable, those languages are marked and kept out of "ALL_CALIBRATED".
    if d.get("status") == "PARTIAL" and isinstance(d.get("valid_languages"), dict) and d["valid_languages"]:
        uncalibrated.update(lang for lang, ok in d["valid_languages"].items() if not ok)
    elif d.get("status") != "COMPLETE":
        raise SystemExit(f"{path}: status {d.get('status')!r}")
    items_of.last_uncalibrated = uncalibrated
    conds = sorted({str(i.get("condition")) for i in d["items"]})
    if condition is None and len(conds) > 1:
        raise SystemExit(f"{path}: several conditions {conds}: name one with --condition (they must not be pooled into one sentence unit)")
    out = {}
    for i in d["items"]:
        if condition is not None and str(i.get("condition")) != condition:
            continue
        if i.get("hit_max_frames") is None:            # a missing field must not read as "not at the cap"
            raise SystemExit(f"{path}: item {i.get('filename')} has no hit_max_frames")
        key = (str(i["language"]), str(i["filename"]), str(i.get("seed")))
        if key in out:
            raise SystemExit(f"{path}: item {key} twice")
        out[key] = (i["edits"] / i["ref_len"] if i.get("ref_len") else None, bool(i["hit_max_frames"]))
    if not out:
        raise SystemExit(f"{path}: no item" + (f" of condition {condition!r}" if condition is not None else ""))
    return out


def _one(cand, base, both, unit, compare, boot):
    """One comparison over the item keys `both`; `unit(key)` = what is independent (the sentence)."""
    known = [k for k in both if cand[k][0] is not None and base[k][0] is not None]
    units = len({unit(k) for k in known})
    interval = "boot" if units >= 30 else "t"          # the percentile bootstrap over-rejects with few units (stit.paired)
    per = compare([(unit(k), cand[k][0], base[k][0]) for k in both], kind="numeric", interval=interval, boot=boot)
    cap = compare([(unit(k), cand[k][1], base[k][1]) for k in both], kind="binary")
    return {"items_paired": len(both), "items_with_error_on_both": len(known), "interval": interval,
            "per_candidate": _mean([cand[k][0] for k in known]), "per_baseline": _mean([base[k][0] for k in known]), "per": per,
            "at_cap_candidate": sum(cand[k][1] for k in both), "at_cap_baseline": sum(base[k][1] for k in both), "at_cap": cap}


def pair(cand, base, compare, boot, uncalibrated=frozenset()):
    """Per language, and "ALL" = every language together (units = language + sentence)."""
    res = {}
    langs = sorted({k[0] for k in cand} | {k[0] for k in base})
    for lang in langs:
        keys = sorted(k for k in set(cand) | set(base) if k[0] == lang)
        both = [k for k in keys if k in cand and k in base]
        res[lang] = {**_one(cand, base, both, lambda k: k[1], compare, boot),
                     "only_candidate": sum(k not in base for k in keys), "only_baseline": sum(k not in cand for k in keys)}
    for lang in langs:
        res[lang]["recogniser_calibrated"] = lang not in uncalibrated
    if len(langs) > 1:
        both = sorted(set(cand) & set(base))
        res["ALL"] = {**_one(cand, base, both, lambda k: (k[0], k[1]), compare, boot),
                      "only_candidate": len(set(cand) - set(base)), "only_baseline": len(set(base) - set(cand))}
        ok = [k for k in both if k[0] not in uncalibrated]
        if uncalibrated & set(langs) and ok:               # the same over the languages the recogniser can judge
            res["ALL_CALIBRATED"] = {**_one(cand, base, ok, lambda k: (k[0], k[1]), compare, boot), "only_candidate": 0, "only_baseline": 0,
                                     "languages": sorted({k[0] for k in ok})}
    return res


def _mean(v):
    return round(sum(v) / len(v), 6) if v else None


def _f(x, spec):
    return "—" if x is None else format(x, spec)


def main(argv):
    boot, condition = 10000, None
    if "--boot" in argv:
        i = argv.index("--boot"); boot = int(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    if "--condition" in argv:
        i = argv.index("--condition"); condition = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    if len(argv) < 2:
        print(__doc__, file=sys.stderr); return 2
    try:
        from stit.paired import compare
    except Exception as e:
        print(f"STIT is not importable ({e}): set PYTHONPATH to its src directory", file=sys.stderr); return 3
    out = argv[0]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    unusable = []
    res = {"schema": "upb-paired-recognition/2", "statistic": "stit.paired.compare (numeric: percentile bootstrap over sentences with at least 30 of them, else the t interval; binary: sign test over sentences)", "bootstrap": boot, "condition": condition,
           "note": "per-item error = edits / reference length, averaged per sentence over its seeds; the corpus-level rate of the readout tables weights by length and can differ", "pairs": {}}
    for spec in argv[1:]:
        name, files = spec.split("=", 1)
        c, b = files.split(":", 1)
        if name in res["pairs"]:
            raise SystemExit(f"pair {name} given twice")
        cand_items = items_of(c, condition)
        u_cand = set(items_of.last_uncalibrated)
        base_items = items_of(b, condition)
        u_base = set(items_of.last_uncalibrated)
        r = res["pairs"][name] = pair(cand_items, base_items, compare, boot, u_cand | u_base)
        for lang, v in r.items():
            p, k = v["per"], v["at_cap"]
            if not v["items_paired"]:
                unusable.append(f"{name} {lang}")
                print(f"{name:26} {lang:3} NO PAIRED ITEM (candidate only {v['only_candidate']}, baseline only {v['only_baseline']})")
                continue
            lang = lang if v.get("recogniser_calibrated", True) else lang + "*"      # * = the recogniser fails its floor on this language
            print(f"{name:26} {lang:3} items {v['items_paired']:4} units {p['units']:4}  error {_f(v['per_candidate'], '.4f')} vs {_f(v['per_baseline'], '.4f')}  change {_f(p.get('mean_change'), '+.4f')} {p.get('interval95')} ({v['interval']}) sign p {p['p_sign']}"
                  f"  | at cap {v['at_cap_candidate']} vs {v['at_cap_baseline']} (sentences worse {k['units_worse']}, better {k['units_better']}, p {k['p_sign']})"
                  + (f"  unpaired {v['only_candidate']} / {v['only_baseline']}" if v["only_candidate"] or v["only_baseline"] else ""))
    res["unusable_pairs"] = unusable
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return 4 if unusable else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
