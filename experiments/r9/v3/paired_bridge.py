"""Paired sentence / item bootstrap of the bridge arm against the historical arm (same panels, same seeds).
usage: paired_bridge.py LABEL_A=DIR LABEL_B=DIR  -> differences B - A with 95 % intervals (2000 resamples, seed 0)"""
import json, random, sys, importlib.util
from collections import defaultdict
spec = importlib.util.spec_from_file_location("st", "v3/split_table.py"); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
(la, da), (lb, db) = [x.split("=", 1) for x in sys.argv[1:3]]

def tokens(d):
    out = defaultdict(lambda: defaultdict(lambda: {"marked": [], "plain": []}))
    for line in open(f"{d}/kab_tokens.jsonl", encoding="utf-8"):
        t = json.loads(line)
        if "rec" not in t and "member" in t:
            if t.get("judged_marked") is not None and t.get("flags", "present") == "present" and t.get("role") != "reference":
                out[t["pair"]][t["filename"]][t["member"]].append(float(bool(t["judged_marked"])))
            continue
        if t.get("rec") != "token" or t.get("role") == "reference" or t.get("status") != "ok":
            continue
        for pair, score in (t.get("scores") or {}).items():
            m, p = pair.split("|"); sym = t["sym"].replace("ː", "")
            if sym in (m, p):
                out[pair][t["filename"]]["marked" if sym == m else "plain"].append(float(score > 0))
    return out

def per(d):
    rec = json.load(open(f"{d}/preserve/recognition.json", encoding="utf-8"))
    return {(i["filename"]): (i["language"], st.edit_distance(i["ref"], i.get("hyp") or []) / len(i["ref"])) for i in rec["items"] if i.get("ref") and i["language"] in st.CALIBRATED}

def caps(d):
    out = {}
    for name in ("kab", "host", "kabvoice"):
        for r in json.load(open(f"{d}/{name}/results.json"))["records"]:
            out[(name, r.get("filename") or r.get("text_id"))] = float(bool(r.get("hit_max_frames")))
    for r in json.load(open(f"{d}/preserve/recognition_input.json"))["records"]:
        out[("preserve", r["filename"])] = float(bool(r.get("hit_max_frames")))
    return out

def boot(keys, stat, n=2000):
    rng, vals = random.Random(0), []
    for _ in range(n):
        ks = [rng.choice(keys) for _ in keys]
        v = stat(ks)
        if v is not None: vals.append(v)
    vals.sort()
    return vals[int(.025 * len(vals))], vals[int(.975 * len(vals)) - 1]

ta, tb = tokens(da), tokens(db)
print(f"{lb} - {la}")
for pair in ("q|k", "zˤ|z", "sˤ|s", "ħ|h"):
    for member, name in (("marked", "recall"), ("plain", "twin FA")):
        keys = sorted(set(ta[pair]) & set(tb[pair]))
        def stat(ks, m=member, p=pair):
            a = [v for k in ks for v in ta[p][k][m]]; b = [v for k in ks for v in tb[p][k][m]]
            return (sum(b) / len(b) - sum(a) / len(a)) if a and b else None
        point = stat(keys)
        if point is None: continue
        lo, hi = boot(keys, stat)
        n = sum(len(ta[pair][k][member]) for k in keys)
        print(f"  {pair} {name:8s} {point:+.3f} [{lo:+.3f}, {hi:+.3f}]  ({n} tokens, {len(keys)} sentences)")
pa, pb = per(da), per(db)
keys = sorted(set(pa) & set(pb))
for lang in (None, "sw", "xh"):
    ks0 = [k for k in keys if lang is None or pa[k][0] == lang]
    stat = lambda ks: sum(pb[k][1] - pa[k][1] for k in ks) / len(ks)
    lo, hi = boot(ks0, stat)
    print(f"  preserve PER {lang or 'all calibrated (item mean)':28s} {stat(ks0):+.4f} [{lo:+.4f}, {hi:+.4f}]  ({len(ks0)} items)")
ca, cb = caps(da), caps(db)
keys = sorted(set(ca) & set(cb)); stat = lambda ks: sum(cb[k] - ca[k] for k in ks) / len(ks)
lo, hi = boot(keys, stat)
print(f"  frame-cap rate {stat(keys):+.4f} [{lo:+.4f}, {hi:+.4f}]  ({int(sum(ca[k] for k in keys))} -> {int(sum(cb[k] for k in keys))} of {len(keys)} recordings)")
