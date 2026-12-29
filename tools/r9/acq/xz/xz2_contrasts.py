#!/usr/bin/env python3
"""Direct matched contrasts on the replacement held-out panel (pure reading of the token exports; CPU).

Every system was generated on the SAME panel rows with the same prompts, seed and guidance and scored by one scorer,
so systems are compared token by token. Unit of resampling: the SPEAKER (cluster bootstrap, 4,000 draws, fixed seed).
Inventory: the tokens of the pair that the probe scored on the REAL recordings (a token the probe cannot score on
real speech is in no rate). A token of the inventory that a system's export does not score (flagged, unlocated, file
abstained) is `missing`: rates are given on scored tokens, with coverage, and with the conservative bound (missing
marked token = miss; missing plain token = false alarm).

Reported per subset of rows (all; rows outside the standard readout's 200; those whose speaker is not in the 200):
  absolute     recall on the marked member, false alarm on the plain twin, for every system
  parent       held-out arm minus parent and seen arm minus parent, per encoder (paired)
  recovered    (held-out - parent) / (seen - parent) per encoder: the fraction of the supervised gain obtained without
               the target segment; CI from the same resamples; undefined draws (denominator <= 0.05) are counted
  direct       held-out arm of encoder A minus held-out arm of encoder B (paired), and the difference of their
               parent-relative gains (the parents differ)
usage: xz2_contrasts.py PANEL.jsonl KAB_EVAL.jsonl OUT.json PAIR ENCODER=PARENT_DIR,SEEN_DIR,HELDOUT_DIR [...]"""
import hashlib
import json
import random
import sys
from collections import defaultdict

DRAWS, SEED = 4000, 20261211


def load(d, pair):
    """-> (reference inventory {(file, j): member}, system judgments {(file, j): bool})"""
    marked, plain = pair.split("|")
    msyms, psyms = {marked, marked + "ː"}, {plain, plain + "ː"}
    inv, got, other = {}, {}, set()
    for line in open(f"{d}/kab_tokens.jsonl", encoding="utf-8"):
        if not line.strip():
            continue
        t = json.loads(line)
        if t.get("rec") != "token" or t.get("status") != "ok" or pair not in (t.get("scores") or {}):
            continue
        key = (t["filename"], t["j"])
        sym = str(t["sym"])
        if sym not in msyms | psyms:
            other.add(sym)                              # a symbol outside the pair's two members (and their geminates): never pooled
            continue
        sc = float(t["scores"][pair])
        if sc != sc:
            raise ValueError(f"{d}: NaN score for {key}")
        if t.get("role") == "reference":
            inv[key] = "marked" if sym in msyms else "plain"
        else:
            if key in got:
                raise ValueError(f"{d}: two system records for token {key}")
            got[key] = sc
    if other:
        print(f"NOTE {d}: symbols outside the pair left out: {sorted(other)}", file=sys.stderr)
    return inv, got


def ci(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None

    def q(p):                                            # linear interpolation
        x = p * (len(vals) - 1); i = int(x); j = min(i + 1, len(vals) - 1)
        return vals[i] + (vals[j] - vals[i]) * (x - i)
    return [round(q(0.025), 3), round(q(0.975), 3)]


def rate(keys, got, missing_as=None):
    xs = [(got[k] > 0) if k in got else missing_as for k in keys]
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs)) if xs else None


def resamples(spk_keys, tag):
    """ONE list of speaker resamples per (subset, member), seeded by its own name: every statistic of the subset reads
    the same draws, and adding a system or changing the argument order changes no interval."""
    spk = sorted(spk_keys)
    rng = random.Random(f"{SEED}|{tag}|{len(spk)}")
    return [[k for s in (rng.choice(spk) for _ in spk) for k in spk_keys[s]] for _ in range(DRAWS)]


def boot(draws, fn):
    return [fn(keys) for keys in draws]


def auc(keys_marked, keys_plain, got):
    """Threshold-free separation of the two members by the probe score (Mann-Whitney); None without both."""
    a, b = [got[k] for k in keys_marked if k in got], [got[k] for k in keys_plain if k in got]
    if not a or not b:
        return None
    return sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))


def analyse(systems, inv, speaker, rows, pair, tag="all"):
    res = {"absolute": {}, "parent": {}, "recovered": {}, "direct": {}}
    keys = {m: [k for k, v in inv.items() if v == m and k[0] in rows] for m in ("marked", "plain")}
    by_spk = {m: defaultdict(list) for m in keys}
    for m in keys:
        for k in keys[m]:
            by_spk[m][speaker[k[0]]].append(k)
    res["inventory"] = {"marked_tokens": len(keys["marked"]), "plain_tokens": len(keys["plain"]), "rows": len({k[0] for m in keys for k in keys[m]}), "speakers": len(by_spk["marked"]),
                        "plain_speakers": len(by_spk["plain"])}
    if not keys["marked"] or not keys["plain"]:
        return res
    D = {m: resamples(by_spk[m], f"{tag}|{m}") for m in keys}
    allspk = defaultdict(list)
    for m in keys:
        for s_, ks in by_spk[m].items():
            allspk[s_] += ks
    DJ = resamples(allspk, f"{tag}|joint")                 # joint draws (both members) for recall - false alarm and the AUC
    mset = set(keys["marked"])
    disc = lambda ks, g: (lambda r, f: None if r is None or f is None else r - f)(rate([k for k in ks if k in mset and k in g], g), rate([k for k in ks if k not in mset and k in g], g))  # noqa: E731
    for name, got in systems.items():
        o = {}
        for m, label, worst in (("marked", "recall", False), ("plain", "false_alarm", True)):
            sc = [k for k in keys[m] if k in got]
            o[label] = {"rate": rate(sc, got), "ci95": ci(boot(D[m], lambda ks: rate([k for k in ks if k in got], got))), "scored": len(sc), "inventory": len(keys[m]),
                        "missing_conservative": rate(keys[m], got, worst)}
        both = keys["marked"] + keys["plain"]
        o["discrimination"] = {"recall_minus_fa": disc(both, got), "ci95": ci(boot(DJ, lambda ks: disc(ks, got))),
                               "auc": auc(keys["marked"], keys["plain"], got), "auc_ci95": ci(boot(DJ, lambda ks: auc([k for k in ks if k in mset], [k for k in ks if k not in mset], got)))}
        res["absolute"][name] = o

    def diff(a, b, m):
        ga, gb = systems[a], systems[b]
        common = lambda ks: [k for k in ks if k in ga and k in gb]                       # noqa: E731
        d = lambda ks: (lambda c: (rate(c, ga) - rate(c, gb)) if c else None)(common(ks))  # noqa: E731
        ks = keys[m]                                                                      # two-sided bounds: every missing token of A at its worst and of B at its best, and the reverse
        bounds = [rate(ks, ga, False) - rate(ks, gb, True), rate(ks, ga, True) - rate(ks, gb, False)] if ks else None
        dr = boot(D[m], d)
        return {"diff": d(ks), "ci95": ci(dr), "undefined_draws": sum(x is None for x in dr), "common_tokens": len(common(ks)), "missing_first": sum(k not in ga for k in ks),
                "missing_second": sum(k not in gb for k in ks), "missing_bounds": bounds}
    encs = sorted({n.split(":")[0] for n in systems})
    for e in encs:
        pe, a4, xz = f"{e}:parent", f"{e}:seen", f"{e}:heldout"
        res["parent"][e] = {"heldout_minus_parent": {"recall": diff(xz, pe, "marked"), "false_alarm": diff(xz, pe, "plain")},
                            "seen_minus_parent": {"recall": diff(a4, pe, "marked"), "false_alarm": diff(a4, pe, "plain")},
                            "heldout_minus_seen": {"recall": diff(xz, a4, "marked"), "false_alarm": diff(xz, a4, "plain")}}
        g = {n: systems[n] for n in (pe, a4, xz)}

        def frac(ks):
            c = [k for k in ks if all(k in g[n] for n in g)]
            if not c:
                return None
            den = rate(c, g[a4]) - rate(c, g[pe])
            return (rate(c, g[xz]) - rate(c, g[pe])) / den if den > 0.05 else None
        draws = boot(D["marked"], frac)
        res["recovered"][e] = {"fraction": frac(keys["marked"]), "ci95": ci(draws), "undefined_draws": sum(d is None for d in draws),
                               "common_tokens": len([k for k in keys["marked"] if all(k in g[n] for n in g)])}
    for i, a in enumerate(encs):
        for b in encs[i + 1:]:
            xa, xb, pa, pb = (systems[f"{a}:heldout"], systems[f"{b}:heldout"], systems[f"{a}:parent"], systems[f"{b}:parent"])

            def did(ks, m="marked"):
                c = [k for k in ks if k in xa and k in xb and k in pa and k in pb]
                return ((rate(c, xa) - rate(c, pa)) - (rate(c, xb) - rate(c, pb))) if c else None
            res["direct"][f"{a} - {b}"] = {"heldout_recall": diff(f"{a}:heldout", f"{b}:heldout", "marked"), "heldout_false_alarm": diff(f"{a}:heldout", f"{b}:heldout", "plain"),
                                           "seen_recall": diff(f"{a}:seen", f"{b}:seen", "marked"),
                                           "parent_relative_gain_difference": {"diff": did(keys["marked"]), "ci95": ci(boot(D["marked"], did))},
                                           "heldout_discrimination": (lambda dd: {"diff": dd(keys["marked"] + keys["plain"]), "ci95": ci(boot(DJ, dd))})(
                                               lambda ks: (lambda x, y: None if x is None or y is None else x - y)(disc(ks, xa), disc(ks, xb)))}
    return res


def fmt(x):
    return "   n/a" if x is None else f"{x:+.3f}" if isinstance(x, float) else str(x)


def main(argv):
    panel, kab_eval, out, pair = argv[:4]          # kab_eval: the manifest, or a standard readout's kab/results.json (its recorded rows are then used)
    rows = [json.loads(x) for x in open(panel, encoding="utf-8") if x.strip()]
    speaker = {r["filename"]: r["speaker"] for r in rows}
    if kab_eval.endswith("results.json"):
        std = json.load(open(kab_eval, encoding="utf-8"))["records"]
    else:
        allrows = [json.loads(x) for x in open(kab_eval, encoding="utf-8") if x.strip()]
        std = sorted(allrows, key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())[:200]
    std_files, std_spk = {r["filename"] for r in std}, {r["speaker"] for r in std}
    marked = pair.split("|")[0]
    emph = lambda ipa: "ˤ" in str(ipa).replace(marked, "")                                  # noqa: E731  another pharyngealised segment than the target
    subsets = {"all": set(speaker), "outside_standard_200": {f for f in speaker if f not in std_files},
               "outside_standard_200_and_new_speaker": {f for f in speaker if f not in std_files and speaker[f] not in std_spk},
               "no_other_emphatic_in_sentence": {r["filename"] for r in rows if not emph(r["ipa"])},
               "prompt_without_any_emphatic": {r["filename"] for r in rows if "ˤ" not in str(r.get("prompt_ipa", "ˤ"))}}
    systems, inv, dropped = {}, None, {}
    for spec in argv[4:]:
        enc, dirs = spec.split("=", 1)
        for role, d in zip(("parent", "seen", "heldout"), dirs.split(",")):
            i, got = load(d, pair)
            if inv is not None and i != inv:
                print(f"NOTE: the reference inventory of {enc}:{role} differs from the first system's ({len(i)} vs {len(inv)} tokens): the common part is used", file=sys.stderr)
                dropped[f"{enc}:{role}"] = sorted(str(k) for k in set(inv) ^ set(i))[:50]
                inv = {k: v for k, v in inv.items() if i.get(k) == v}
            elif inv is None:
                inv = i
            systems[f"{enc}:{role}"] = got
    res = {"schema": "upb-xz2-contrasts/2", "pair": pair, "draws": DRAWS, "unit": "speaker", "reference_inventory_differences": dropped, "subsets": {}}
    for name, sub in subsets.items():
        r = res["subsets"][name] = analyse(systems, inv, speaker, sub, pair, name)
        print(f"\n===== {name}: {r['inventory']}")
        if not r["absolute"]:
            continue
        for s, o in r["absolute"].items():
            rc, fa = o["recall"], o["false_alarm"]
            print(f"  {s:18} recall {fmt(rc['rate'])} {rc['ci95']} scored {rc['scored']}/{rc['inventory']} (missing = miss: {fmt(rc['missing_conservative'])})   "
                  f"twin FA {fmt(fa['rate'])} {fa['ci95']} scored {fa['scored']}/{fa['inventory']} (missing = FA: {fmt(fa['missing_conservative'])})   recall-FA {fmt(o['discrimination']['recall_minus_fa'])} {o['discrimination']['ci95']} AUC {fmt(o['discrimination']['auc'])} {o['discrimination']['auc_ci95']}")
        for e, o in r["parent"].items():
            for k, v in o.items():
                print(f"  {e:8} {k:22} recall {fmt(v['recall']['diff'])} {v['recall']['ci95']} (n {v['recall']['common_tokens']}; bounds with missing tokens {v['recall']['missing_bounds']})   "
                      f"FA {fmt(v['false_alarm']['diff'])} {v['false_alarm']['ci95']}")
            f = r["recovered"][e]
            print(f"  {e:8} fraction of the supervised gain recovered without the segment: {fmt(f['fraction'])} {f['ci95']} (undefined draws {f['undefined_draws']}/{DRAWS})")
        for k, v in r["direct"].items():
            print(f"  DIRECT {k:16} held-out recall {fmt(v['heldout_recall']['diff'])} {v['heldout_recall']['ci95']} (bounds with missing tokens {v['heldout_recall']['missing_bounds']})  "
                  f"held-out FA {fmt(v['heldout_false_alarm']['diff'])} {v['heldout_false_alarm']['ci95']}  seen recall {fmt(v['seen_recall']['diff'])} {v['seen_recall']['ci95']}  "
                  f"gain over own parent, difference {fmt(v['parent_relative_gain_difference']['diff'])} {v['parent_relative_gain_difference']['ci95']}  held-out (recall-FA) difference {fmt(v['heldout_discrimination']['diff'])} {v['heldout_discrimination']['ci95']}")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
