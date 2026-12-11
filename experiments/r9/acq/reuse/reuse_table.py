#!/usr/bin/env python3
"""Readout of the reuse decomposition of one or more models (text x voice x language id), from run_reuse.sh.

Kabyle text (K cells), per contrast whose `*|all` probe cell is validated: target recall (marked member judged
marked), twin false alarm (plain member judged marked), tokens / sentences, and the PAIRED difference of recall
against the in-donor cell K_KV.true (Kabyle voice, Kabyle id) with a cluster bootstrap over sentences (the same
sentences and noise stream are generated in every cell).
Host text (H cells), per contrast, pooled over the (language, contrast, medial) cells usable by the real-speech
calibration: edited-phone rate, control-twin rate (false alarm), d = edited - control with a bootstrap over pair
units, and the paired difference of d against H_HV.true (host voice, own language id).
Per cell: frame caps (EOS failures) and, when run_reuse_content.sh was run, the independent recogniser's phone
error rate and deletion rate. No ZIPA cell exists for Kabyle: K-cell content values are relative between cells
only (same sentences), never an absolute content verdict.
`--no-capped` repeats everything on recordings that did not hit the frame cap (sensitivity, not the main table).

usage: reuse_table.py PAIRS.json REALCAL.json [--no-capped] MODEL_DIR [MODEL_DIR ...]"""
import json
import os
import random
import sys
from collections import defaultdict

NOCAP, args, pairs_all, cal = False, [], [], {}


def load_args(argv):
    global NOCAP, args, pairs_all, cal
    NOCAP = "--no-capped" in argv
    args = [a for a in argv if a != "--no-capped"]
    pairs_all = json.load(open(args[0], encoding="utf-8"))
    cal = json.load(open(args[1], encoding="utf-8"))["cells"]


K_CELLS = [("K_KV", "true", "kab voice, kab id"), ("K_KV", "null", "kab voice, null id"), ("K_KV_Lhost", "true", "kab voice, host id"),
           ("K_HV", "true", "host voice, kab id"), ("K_HV", "null", "host voice, null id"), ("K_HV_Lhost", "true", "host voice, host id")]
H_CELLS = [("H_HV", "true", "host voice, own id"), ("H_HV", "null", "host voice, null id"), ("H_HV_Lkab", "true", "host voice, kab id"),
           ("H_KV", "true", "kab voice, own id"), ("H_KV", "null", "kab voice, null id"), ("H_KV_Lkab", "true", "kab voice, kab id")]
PAIRS = ["q|k", "zˤ|z", "ðˤ|ð", "tˤ|t", "sˤ|s", "ħ|h", "ʕ|ʁ"]


def ci(samples):
    s = sorted(samples)
    return f"[{s[int(.025 * len(s))]:+.2f},{s[int(.975 * len(s)) - 1]:+.2f}]"


def rate(xs):
    return sum(xs) / len(xs) if xs else None


def fmt(x):
    return "  -  " if x is None else f"{x:.2f}"


def capped(model, cell, mode):
    p = f"{model}/{cell}/results.json"
    if not os.path.exists(p):
        return None
    recs = [r for r in json.load(open(p, encoding="utf-8"))["records"] if r["condition"] == f"upb_{mode}_cfg2"]
    return {r["filename"] for r in recs if r["hit_max_frames"]}, len(recs)


def content(model, cell, mode, drop=None):
    p = f"{model}/content/{cell}/results.json"
    if not os.path.exists(p):
        return ""
    d = json.load(open(p, encoding="utf-8"))
    return content_summary(d["items"], f"upb_{mode}_cfg2", drop)


def item_name(it):
    """The recording an item of the content scorer belongs to (the generation record's filename), or None."""
    for k in ("filename", "file", "wav_file", "id"):
        if it.get(k):
            return os.path.basename(str(it[k]))
    return None


def content_summary(items, condition, drop=None):
    """Mean per-utterance phone error rate and deletion rate of one condition. The scorer writes the deletion COUNT
    ("del") and the reference length ("n"), not a rate. An item without a measured error rate or with an empty
    reference is a missing value: it is counted and reported, never averaged in as zero.
    `drop` (the --no-capped variant): recordings at the frame cap, by file name; their items are left out and
    counted. `drop` = None means no exclusion was asked. If an exclusion was asked and the items carry no recording
    name, nothing can be excluded: the line says so instead of printing an unfiltered mean under the filtered title."""
    per = dele = 0.0
    n = missing = excluded = 0
    names = {os.path.basename(str(x)) for x in drop} if drop is not None else None
    own = [it for it in items if it["condition"] == condition]
    if names is not None and own and all(item_name(it) is None for it in own):
        return f"  zipa NOT FILTERED: the content items carry no recording name ({len(own)} items, capped ones included: not shown)"
    for it in own:
        if names is not None and item_name(it) in names:
            excluded += 1
            continue
        if it.get("per") is None or not it.get("n") or it.get("del") is None:
            missing += 1
            continue
        n += 1
        per += it["per"]
        dele += it["del"] / it["n"]
    tail = f", {excluded} at the cap excluded" if names is not None else ""
    if not n:
        return f"  zipa not measured ({missing} items{tail})" if missing or excluded else ""
    return f"  zipa PER {per / n:.3f} del {dele / n:.3f} (n={n}{f', {missing} not measured' if missing else ''}{tail})"


def k_tokens(model, cell, mode, drop):
    p = f"{model}/tokens_{cell}.{mode}.jsonl"
    if not os.path.exists(p):
        return None
    out = defaultdict(lambda: defaultdict(lambda: {"marked": [], "plain": []}))  # pair -> sentence -> member -> [0/1]
    lines = used = 0
    for line in open(p, encoding="utf-8"):
        t = json.loads(line)
        lines += 1
        if "rec" in t:                               # scorer schema of 2026-12-10: one record per token, scores per pair
            if t["rec"] != "token" or t.get("role") == "reference" or t.get("status") != "ok" or t["filename"] in drop:
                continue
            sym = t["sym"].replace("ː", "")
            for pair, score in (t.get("scores") or {}).items():
                marked, plain = pair.split("|")
                if sym in (marked, plain):
                    out[pair][t["filename"]]["marked" if sym == marked else "plain"].append(float(score > 0)); used += 1
            continue
        if t.get("flags") != "present" or t.get("judged_marked") is None or t["filename"] in drop:
            continue
        out[t["pair"]][t["filename"]][t["member"]].append(float(t["judged_marked"])); used += 1
    if lines and not used and not drop:
        raise SystemExit(f"{p}: {lines} records and no usable token: unknown token schema, refusing to print an empty table")
    return out


def validated(model, cell, mode):
    p = f"{model}/probe_{cell}.{mode}.json"
    ok = set()
    for c in json.load(open(p, encoding="utf-8"))["cells"].values():
        if c["position"] == "*" and c["novelty"] == "all" and c.get("calibration") == "validated":
            ok.add(c["pair"])
    return ok


def paired_recall(a, b, n=2000):
    """recall(a) - recall(b) on marked tokens, resampling the sentences present in BOTH cells (paired: with capped
    recordings excluded the two cells can hold different sentences)."""
    keys = sorted(set(a) & set(b))
    if len(keys) < 5:
        return ""
    rng, vals = random.Random(0), []
    for _ in range(n):
        ka = [rng.choice(keys) for _ in keys]
        xa = [v for k in ka for v in a.get(k, {}).get("marked", [])]
        xb = [v for k in ka for v in b.get(k, {}).get("marked", [])]
        if xa and xb:
            vals.append(rate(xa) - rate(xb))
    return ci(vals) if len(vals) > n / 2 else ""


def h_units(model, cell, mode, contrast, drop):
    p = f"{model}/h1_{cell}.{mode}.json"
    if not os.path.exists(p):
        return None
    recs = {r["text_id"]: r for r in json.load(open(p, encoding="utf-8"))["records"]}

    def marked(tid, pr):
        r = recs.get(tid)
        if r is None or (NOCAP and (r.get("hit_max_frames") or tid in drop)):
            return None                              # `drop`: capped recordings of this cell from the generation records
        t = r.get("targets", {}).get(str(pr["phone_index"]))
        if not t or t.get("status") != "ok" or contrast not in t.get("scores", {}):
            return None
        return float(t["scores"][contrast] > 0)

    units, ed, ct, tried = defaultdict(list), [], [], 0
    for pr in pairs_all:
        if pr["contrast"] != contrast or not cal.get(f"{pr['language']}|{contrast}|medial", {}).get("usable"):
            continue
        tried += 1
        e, c = marked(pr["edited"], pr), marked(pr["control"], pr)
        if e is None or c is None:
            continue
        ed.append(e); ct.append(c); units[pr["unit"]].append(e - c)
    return {"units": {k: sum(v) / len(v) for k, v in units.items()}, "ed": rate(ed), "ct": rate(ct), "n": len(ed), "tried": tried,
            "caps": sum(bool(r.get("hit_max_frames")) or tid in drop for tid, r in recs.items()), "recs": len(recs)}


def boot_mean(units, other=None, n=2000):
    keys = sorted(set(units) & set(other)) if other is not None else sorted(units)
    if len(keys) < 5:
        return ""
    rng, vals = random.Random(0), []
    for _ in range(n):
        ks = [rng.choice(keys) for _ in keys]
        vals.append(sum(units[k] - (other[k] if other is not None else 0.0) for k in ks) / len(ks))
    return ci(vals)


if __name__ == "__main__":
    load_args(sys.argv[1:])
    for model in args[2:]:
        name = os.path.basename(model.rstrip("/"))
        print(f"\n===== {name}{'  (recordings at the frame cap excluded)' if NOCAP else ''}")
        print("-- Kabyle text: recall on the marked phone / false alarm on the plain twin  (tokens marked:plain, sentences); paired CI of recall vs kab voice + kab id")
        ref = None
        for cell, mode, label in K_CELLS:
            cp = capped(model, cell, mode)
            if cp is None or not os.path.exists(f"{model}/probe_{cell}.{mode}.json"):
                print(f"{label:22s} not available yet")
                continue
            toks = k_tokens(model, cell, mode, cp[0] if NOCAP else set())
            if toks is None:
                print(f"{label:22s} not available yet")
                continue
            val = validated(model, cell, mode)
            is_ref = (cell, mode) == K_CELLS[0][:2]
            if is_ref:
                ref = toks                           # only the named reference cell; never "the first one available"
            print(f"{label:22s} caps {len(cp[0])}/{cp[1]}{content(model, cell, mode, cp[0] if NOCAP else None)}")
            for pr in PAIRS:
                if pr not in toks:
                    continue
                m = [v for s in toks[pr].values() for v in s["marked"]]
                pl = [v for s in toks[pr].values() for v in s["plain"]]
                note = "" if pr in val else "  [probe cell not validated: not for conclusions]"
                d = "" if is_ref else ("  d_recall (reference cell not available)" if ref is None else "  d_recall " + paired_recall(toks[pr], ref.get(pr, {})))
                print(f"    {pr:6s} recall {fmt(rate(m))}  twin FA {fmt(rate(pl))}  ({len(m)}:{len(pl)} tok, {len(toks[pr])} sent){d}{note}")
        print("-- Host text (usable calibration cells pooled): edited / control twin, d with CI over pair units; paired CI of d vs host voice + own id")
        for contrast in sorted({p["contrast"] for p in pairs_all}):
            href, lines = None, []
            for cell, mode, label in H_CELLS:
                cp = capped(model, cell, mode)
                h = h_units(model, cell, mode, contrast, cp[0] if cp and NOCAP else set())
                if h is None:
                    lines.append(f"    {label:22s} not available yet")
                    continue
                if not h["tried"]:
                    lines = []
                    break
                is_href = (cell, mode) == H_CELLS[0][:2]
                if is_href:
                    href = h
                d = rate(list(h["units"].values()))
                vs = "" if is_href else ("  vs ref (reference cell not available)" if href is None else "  vs ref " + boot_mean(h["units"], href["units"]))
                lines.append(f"    {label:22s} edited {fmt(h['ed'])}  control {fmt(h['ct'])}  d {'' if d is None else f'{d:+.2f}'} {boot_mean(h['units'])}"
                             f"  (n={h['n']}/{h['tried']} pairs, {len(h['units'])} units; caps {h['caps']}/{h['recs']}){vs}{content(model, cell, mode, cp[0] if cp and NOCAP else None)}")
            if lines:
                print(f"  {contrast}")
                print("\n".join(lines))
