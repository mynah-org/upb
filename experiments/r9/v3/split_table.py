#!/usr/bin/env python3
"""Readout of acquisition evaluations (acq/run_acq_eval.sh output directories) on two disjoint halves of every panel.

Rule fixed on 2026-12-10 before any interpolation or revision-3 result was read: an item belongs to SELECT when the
first hex digit of sha256(SALT + key) is even, to REPORT when it is odd; key = sentence file name (Kabyle probes,
preservation) or pair unit (host-text pairs). A choice between models (interpolation alpha, recipe variant) is made
on SELECT only; the effect is then read on REPORT. ALL is printed for reference and must not be used to choose.

Per model and half: for each Kabyle contrast with a validated probe cell, recall on the marked phone AND false
alarm on the plain twin with token counts; host-text edited / control rates and d for q and zˤ under host and
Kabyle voices; preservation phone error rate (calibrated languages, mean and sw / xh) and frame caps.

`--same A B` checks that two evaluations ran under the same inference contract and produced the same outputs:
share of items with an identical number of generated frames in each panel, and the metric differences on ALL.

usage: split_table.py PAIRS.json REALCAL.json [--same A B ...] LABEL=EVAL_DIR [...]"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import defaultdict

CALIBRATED = ("cs", "en", "it", "sw", "xh")
CONTRASTS = ("q|k", "zˤ|z", "sˤ|s", "ħ|h", "ðˤ|ð")


SALT = "upb-select-report-20261210:"


def half(key: str) -> str:
    """Salted: the panels were built by taking the rows with the smallest unsalted sha256 of the file name, so the
    unsalted digest of every panel item starts with 0 and cannot split anything (found on the first dry run)."""
    return "SELECT" if int(hashlib.sha256((SALT + key).encode()).hexdigest()[0], 16) % 2 == 0 else "REPORT"


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def rate(xs):
    return sum(xs) / len(xs) if xs else None


def fmt(x, n=None):
    return "  -  " if x is None else (f"{x:.2f}" + (f"({n})" if n is not None else ""))


def kab(d: str, which: str) -> dict:
    validated = set()
    p = f"{d}/kab_probe.json"
    if os.path.exists(p):
        for c in json.load(open(p, encoding="utf-8")).get("cells", {}).values():
            if c.get("position") == "*" and c.get("novelty") == "all" and c.get("calibration") == "validated":
                validated.add(c["pair"])
    acc = defaultdict(lambda: {"marked": [], "plain": []})
    if not os.path.exists(f"{d}/kab_tokens.jsonl"):
        return {}
    for line in open(f"{d}/kab_tokens.jsonl", encoding="utf-8"):
        t = json.loads(line)
        # scorer token records: symbol, its probe scores per pair "marked|plain" (> 0 = judged marked). Status "ok"
        # means scored (a `flag` there is an annotation); "flagged_not_scored" / unlocated tokens carry no score
        if "rec" not in t and "member" in t:
            # token files written before the scorer's 2026-12-10 schema: one record per (token, pair), no status
            # field (the few tokens the current scorer flags as not scorable are included there)
            scored = t.get("judged_marked") is not None and t.get("flags", "present") == "present"
            if scored and t.get("role") != "reference" and (which == "ALL" or half(t["filename"]) == which):
                acc[t["pair"]][t["member"]].append(float(bool(t["judged_marked"])))
            continue
        if t.get("rec") != "token" or t.get("role") == "reference" or t.get("status") != "ok":
            continue
        if which != "ALL" and half(t["filename"]) != which:
            continue
        for pair, score in (t.get("scores") or {}).items():
            marked, plain = pair.split("|")
            if t["sym"].replace("ː", "") in (marked, plain):
                acc[pair]["marked" if t["sym"].replace("ː", "") == marked else "plain"].append(float(score > 0))
    return {pr: {"recall": rate(v["marked"]), "fa": rate(v["plain"]), "n": (len(v["marked"]), len(v["plain"])),
                 "validated": pr in validated} for pr, v in acc.items()}


def host(d: str, name: str, pairs: list, cal: dict, which: str) -> dict:
    p = f"{d}/h1_{name}_scores.json"
    if not os.path.exists(p):
        return {}
    recs = {r["text_id"]: r for r in json.load(open(p, encoding="utf-8"))["records"]}
    out = {}
    for contrast in ("q|k", "zˤ|z"):
        ed, ct = [], []
        for pr in pairs:
            if pr["contrast"] != contrast or not cal.get(f"{pr['language']}|{contrast}|medial", {}).get("usable"):
                continue
            if which != "ALL" and half(str(pr["unit"])) != which:
                continue
            vals = []
            for tid in (pr["edited"], pr["control"]):
                t = (recs.get(tid) or {}).get("targets", {}).get(str(pr["phone_index"]))
                vals.append(float(t["scores"][contrast] > 0) if t and t.get("status") == "ok" and contrast in t.get("scores", {}) else None)
            if None not in vals:
                ed.append(vals[0]); ct.append(vals[1])
        out[contrast] = {"edited": rate(ed), "control": rate(ct), "n": len(ed)}
    return out


def preserve(d: str, which: str) -> dict:
    if not (os.path.exists(f"{d}/preserve/recognition.json") and os.path.exists(f"{d}/preserve/recognition_input.json")):
        return {"mean": None, "sw": None, "xh": None, "caps": (0, 0)}
    rec = json.load(open(f"{d}/preserve/recognition.json", encoding="utf-8"))
    per = defaultdict(list)
    for it in rec["items"]:
        if which != "ALL" and half(it["filename"]) != which:
            continue
        if it.get("ref"):
            per[it["language"]].append(edit_distance(it["ref"], it.get("hyp") or []) / len(it["ref"]))
    caps = n = 0
    for r in json.load(open(f"{d}/preserve/recognition_input.json", encoding="utf-8"))["records"]:
        if which == "ALL" or half(r["filename"]) == which:
            n += 1; caps += bool(r.get("hit_max_frames"))
    by = {lg: rate(v) for lg, v in per.items()}
    cal = [by[lg] for lg in CALIBRATED if by.get(lg) is not None]
    return {"mean": rate(cal), "sw": by.get("sw"), "xh": by.get("xh"), "caps": (caps, n)}


def frames(d: str) -> dict:
    out = {}
    for name, path in (("kab", "kab/results.json"), ("host", "host/results.json"), ("kabvoice", "kabvoice/results.json"),
                       ("preserve", "preserve/recognition_input.json")):
        p = f"{d}/{path}"
        if os.path.exists(p):
            out[name] = {(r.get("filename") or r.get("text_id"), r.get("seed"), r.get("condition")): r.get("frames")
                         for r in json.load(open(p, encoding="utf-8"))["records"]}
    return out


def main() -> int:
    args = sys.argv[1:]
    same = []
    while "--same" in args:
        i = args.index("--same")
        same.append((args[i + 1], args[i + 2]))
        del args[i:i + 3]
    pairs = json.load(open(args[0], encoding="utf-8"))
    cal = json.load(open(args[1], encoding="utf-8"))["cells"]
    models = dict(a.split("=", 1) for a in args[2:])
    table = {}
    for which in ("SELECT", "REPORT", "ALL"):
        print(f"\n===== {which}" + ("  (choose here)" if which == "SELECT" else "  (report here)" if which == "REPORT" else "  (reference only)"))
        print("model         | Kabyle voice, Kabyle text: recall/FA (tokens)                                   | host text d (ed-ct): host voice q, zˤ ; kab voice q, zˤ | preserve mean sw xh caps")
        for label, d in models.items():
            k, hh, hk, pv = kab(d, which), host(d, "host", pairs, cal, which), host(d, "kabvoice", pairs, cal, which), preserve(d, which)
            table[(label, which)] = {"kab": k, "host": hh, "kabvoice": hk, "preserve": pv}
            kcol = "  ".join(f"{c} {fmt(k[c]['recall'])}/{fmt(k[c]['fa'])} ({k[c]['n'][0]}:{k[c]['n'][1]}){'' if k[c]['validated'] else '*'}"
                             for c in CONTRASTS if c in k)
            dd = lambda x: "  -  " if not x or x["edited"] is None else f"{x['edited'] - x['control']:+.2f}[{x['edited']:.2f}/{x['control']:.2f},n{x['n']}]"  # noqa: E731
            hcol = f"{dd(hh.get('q|k'))} {dd(hh.get('zˤ|z'))} ; {dd(hk.get('q|k'))} {dd(hk.get('zˤ|z'))}"
            print(f"{label:13s} | {kcol:80s} | {hcol} | {fmt(pv['mean'])} {fmt(pv['sw'])} {fmt(pv['xh'])} {pv['caps'][0]}/{pv['caps'][1]}")
    print("\n* probe cell not validated: not for conclusions")
    for a, b in same:
        fa, fb = frames(models[a]), frames(models[b])
        parts = []
        for name in sorted(set(fa) | set(fb)):
            xa, xb = fa.get(name, {}), fb.get(name, {})
            keys = set(xa) & set(xb)
            eq = sum(xa[k] is not None and xa[k] == xb[k] for k in keys)       # a missing frame count is not "identical"
            parts.append(f"{name} {eq}/{len(keys)} identical frame counts ({len(set(xa) ^ set(xb))} unmatched)")
        ta, tb = table[(a, "ALL")], table[(b, "ALL")]
        ra, rb = ta["kab"].get("q|k", {}).get("recall"), tb["kab"].get("q|k", {}).get("recall")
        dq = None if ra is None or rb is None else ra - rb
        dp = None if ta["preserve"]["mean"] is None or tb["preserve"]["mean"] is None else ta["preserve"]["mean"] - tb["preserve"]["mean"]
        print(f"SAME-CONTRACT {a} vs {b}: " + "; ".join(parts) + f"; q recall diff {dq if dq is None else round(dq, 3)}; preserve PER diff {dp if dp is None else round(dp, 4)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
