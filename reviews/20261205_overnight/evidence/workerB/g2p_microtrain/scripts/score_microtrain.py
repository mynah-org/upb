#!/usr/bin/env python3
"""Preregistered readout of the matched micro-training (CPU; PREREG_MICROTRAIN.md is the authority).

    score_microtrain.py --arm BASE=DIR --arm OLD=DIR --arm NEW=DIR --excluded EVAL_EXCLUDED.json --out READOUT.json
        [--margin 0.02] [--boot 10000] [--seed 20261204]

DIR holds fleurs_eval cells (<cell>/report.json, <cell>/wav/<tag>/<lang>/...): af_s5, af_s6, xhsn_s5, xhsn_s6,
eu_s5. Items are paired across arms by (cell seed, lang, item i, voice); an item missing in an arm's rows is scored
as failed-as-empty by fleurs_eval already (report rows carry cer = 1). Items in --excluded are removed from every arm.
Per language (primary: the nine African languages; secondary: EU retention):
  - CER per arm (mean over attempted items), NEW - OLD with a 95 % percentile CI from a sentence-cluster bootstrap
    (sentences resampled with replacement, all seeds / voices of a sentence kept together);
    verdict: SUPERIOR (upper < 0), NON_INFERIOR (upper < margin), INFERIOR (lower > margin), else INCONCLUSIVE;
  - empty / failed and gross (CER >= .5) counts: NEW may not exceed OLD by more than max(1, 5 % of items);
  - duration: per-item generated seconds (wav header), median NEW/OLD ratio within [0.90, 1.10];
  - target-word subset (items whose text contains the changed spelling of a preregistered contrast): CER NEW - OLD
    with CI, direction only (ASR CER is orthographic: a descriptive check, never a pass for the contrast itself);
  - phonetic contrast cells: INCONCLUSIVE (no calibrated instrument for ɓ, ŋɡ, ǁ, rw ʃ, ha t͡sʼ; matrix 2026-12).
BASE (Mixed23 N@14250) is reported beside the arms for scale; decisions compare NEW with OLD only.
"""
import argparse
import collections
import json
import random
import re
import statistics
import sys
from pathlib import Path

AFR = ("zu", "xh", "sn", "yo", "ha", "lg", "rw", "sw", "am")
TARGETS = {"zu": [r"(?<![m])b(?!h)", r"ng(?![cqx])", r"x"], "xh": [r"(?<![m])b(?!h)", r"ng(?![cqx])"],
           "rw": [r"sh(?!w)"], "ha": [r"ts"], "sn": [r"ng"], "lg": [r"nny"], "yo": [r"n[aeiouàáèéìíòóùúẹọ]"]}


def rows_of(d: Path, tag_map: dict):
    out = {}
    for rep in sorted(d.glob("*/report.json")):
        cell = rep.parent.name
        seed = cell.rsplit("_s", 1)[-1]
        for r in json.load(open(rep, encoding="utf-8"))["rows"]:
            if tag_map and r["tag"] not in tag_map:
                continue
            key = (seed, r["lang"], int(r["i"]), r["voice"])
            wav = rep.parent / "wav" / r["tag"] / r["lang"]
            out[key] = {**r, "cell": cell, "wavdir": str(wav)}
    return out


def dur(row):
    try:
        import soundfile as sf
        f = Path(row["wavdir"]) / f"{row['i']}.{row['voice']}.wav"      # fleurs_eval say: <i>.<voice>.wav
        return sf.info(str(f)).duration if f.exists() else None
    except Exception:  # noqa: BLE001
        return None


def boot(keys, a, b, n, rng):
    by = collections.defaultdict(list)
    for k in keys:
        by[(k[1], k[2])].append(k)
    groups = list(by.values())
    obs = statistics.fmean(b[k]["cer"] for k in keys) - statistics.fmean(a[k]["cer"] for k in keys)
    ds = []
    for _ in range(n):
        s = [k for g in (rng.choice(groups) for _ in groups) for k in g]
        ds.append(statistics.fmean(b[k]["cer"] - a[k]["cer"] for k in s))
    ds.sort()
    return obs, ds[int(0.025 * n)], ds[int(0.975 * n) - 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="NAME=DIR[:TAG]")
    ap.add_argument("--excluded", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=0.02); ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261204); ap.add_argument("--no-duration", action="store_true")
    a = ap.parse_args()
    arms = {}
    for spec in a.arm:
        name, rest = spec.split("=", 1)
        d, _, tag = rest.partition(":")
        arms[name] = rows_of(Path(d), {tag} if tag else {})
    excl = set()
    if a.excluded:
        for x in json.load(open(a.excluded)).get("excluded", []):
            excl.add((x["lang"], int(x["i"])))
    old, new = arms["OLD"], arms["NEW"]
    keys_all = sorted(k for k in set(old) & set(new) if (k[1], k[2]) not in excl)
    unpaired = sorted(set(old) ^ set(new))
    rng = random.Random(a.seed)
    res = {"margin": a.margin, "boot": a.boot, "seed": a.seed, "unpaired_items": len(unpaired),
           "excluded_items": sorted(excl), "langs": {}}
    for L in sorted({k[1] for k in keys_all}):
        ks = [k for k in keys_all if k[1] == L]
        obs, lo, hi = boot(ks, old, new, a.boot, rng)
        v = ("SUPERIOR" if hi < 0 else "NON_INFERIOR" if hi < a.margin else "INFERIOR" if lo > a.margin
             else "INCONCLUSIVE")
        cnt = lambda arm, f: sum(1 for k in ks if f(arm[k]))  # noqa: E731
        empty = {n: cnt(arms[n], lambda r: not r.get("hyp")) for n in arms if all(k in arms[n] for k in ks)}
        gross = {n: cnt(arms[n], lambda r: r["cer"] >= 0.5) for n in arms if all(k in arms[n] for k in ks)}
        allow = max(1, round(0.05 * len(ks)))
        e = {"items": len(ks), "sentences": len({k[2] for k in ks}),
             "cer": {n: round(statistics.fmean(arms[n][k]["cer"] for k in ks), 4) for n in arms
                     if all(k in arms[n] for k in ks)},
             "new_minus_old": round(obs, 4), "ci95": [round(lo, 4), round(hi, 4)], "cer_verdict": v,
             "empty": empty, "gross": gross,
             "empty_gross_ok": empty["NEW"] - empty["OLD"] <= allow and gross["NEW"] - gross["OLD"] <= allow}
        if not a.no_duration:
            ratios = [dn / do for k in ks for do, dn in [(dur(old[k]), dur(new[k]))] if do and dn]
            e["duration_ratio_median"] = round(statistics.median(ratios), 4) if ratios else None
            e["duration_ok"] = bool(ratios) and 0.9 <= statistics.median(ratios) <= 1.1
        if L in TARGETS:
            tk = [k for k in ks if any(re.search(p, old[k]["ref"].lower()) for p in TARGETS[L])]
            if len({k[2] for k in tk}) >= 3:
                o, l2, h2 = boot(tk, old, new, a.boot, rng)
                e["target_subset"] = {"items": len(tk), "new_minus_old": round(o, 4), "ci95": [round(l2, 4), round(h2, 4)],
                                      "direction": "improves" if h2 < 0 else "worse" if l2 > 0 else "unresolved"}
            e["phonetic_contrast"] = "INCONCLUSIVE (no calibrated instrument for the changed contrast)"
        res["langs"][L] = e
    afr = {L: v for L, v in res["langs"].items() if L in AFR}
    ok = all(v["cer_verdict"] in ("SUPERIOR", "NON_INFERIOR") and v["empty_gross_ok"] and v.get("duration_ok", True)
             for v in afr.values())
    bad = any(v["cer_verdict"] == "INFERIOR" or not v["empty_gross_ok"] or v.get("duration_ok") is False
              for v in afr.values())
    res["decision"] = "PASS" if ok and afr else "FAIL" if bad else "INCONCLUSIVE"
    json.dump(res, open(a.out, "x"), ensure_ascii=False, indent=1)
    for L, v in res["langs"].items():
        print("LANG", L, v["items"], v["cer"], "d", v["new_minus_old"], v["ci95"], v["cer_verdict"],
              "empty/gross ok" if v["empty_gross_ok"] else "EMPTY/GROSS REGRESSION", v.get("duration_ratio_median"),
              v.get("target_subset", {}).get("direction", ""), flush=True)
    print("DECISION", res["decision"], "unpaired", len(unpaired), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
