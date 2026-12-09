"""Coverage atlas, layer 2 (labelled dataset coverage): what the Mixed23 training manifest actually contains.
Per language: rows, hours, sources; per phone: tokens, rows, languages, word-initial share; per phonetic feature: tokens and
languages. CPU, text only (no audio is read). usage: atlas_exposure.py MANIFEST OUT.json"""
import json, re, sys, collections
from pathlib import Path
S = Path.home() / "fable-upb-staging"; sys.path[:0] = [str(S / "fable-experiments")]
from upb_iface import ipa as I
man, out = sys.argv[1], sys.argv[2]
L = collections.defaultdict(lambda: dict(rows=0, hours=0.0, sources=collections.Counter(), tokens=0))
P = collections.defaultdict(lambda: dict(tokens=0, rows=0, initial=0, langs=collections.Counter()))
F = collections.defaultdict(lambda: dict(tokens=0, langs=collections.Counter())); unk = collections.Counter(); nolang = collections.Counter()
fcache = {}
def feats(s):
    if s not in fcache:
        try: fcache[s] = I.active_features(s)
        except Exception: fcache[s] = None
    return fcache[s]
for n, line in enumerate(open(man)):
    r = json.loads(line); p = r["path"]; m = re.search(r"/data/([a-z]{2,3})(?:\.[a-z0-9_]+)?/", p) or re.search(r"/mls_([a-z]{2})", p) or re.search(r"/([a-z]{2})/(?:train|audio)/", p)
    lg = r.get("lang") or r.get("language") or (m.group(1) if m else None)
    if lg is None: nolang["/".join(p.split("/")[4:8])] += 1; continue
    src = "/".join(p.split("/")[5:7]); l = L[lg]; l["rows"] += 1; l["hours"] += float(r.get("duration", 0)) / 3600; l["sources"][src] += 1
    seen = set()
    for w in r["transcript"].split():
        try: segs = I.phone_string(w)
        except Exception: unk[w[:12]] += 1; continue
        for k, s in enumerate(segs):
            d = P[s]; d["tokens"] += 1; d["langs"][lg] += 1; d["initial"] += k == 0; l["tokens"] += 1
            if s not in seen: seen.add(s); d["rows"] += 1
            f = feats(s)
            if f is None: unk[s] += 1; continue
            for x in f: F[x]["tokens"] += 1; F[x]["langs"][lg] += 1
    if n % 50000 == 0: print(n, flush=True)
res = {"manifest": man, "languages": {k: {**v, "hours": round(v["hours"], 1), "sources": dict(v["sources"])} for k, v in sorted(L.items())},
       "phones": {k: {"tokens": v["tokens"], "rows": v["rows"], "initial_share": round(v["initial"] / v["tokens"], 3), "n_langs": len(v["langs"]), "n_langs_100": sum(c >= 100 for c in v["langs"].values()), "langs": dict(v["langs"].most_common())} for k, v in sorted(P.items(), key=lambda kv: -kv[1]["tokens"])},
       "features": {k: {"tokens": v["tokens"], "n_langs_100": sum(c >= 100 for c in v["langs"].values()), "langs": dict(v["langs"].most_common())} for k, v in sorted(F.items(), key=lambda kv: -kv[1]["tokens"])},
       "unknown_feature_symbols": dict(unk.most_common(60)), "rows_without_language": dict(nolang.most_common(20))}
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print("languages", {k: (v["rows"], v["hours"]) for k, v in res["languages"].items()}); print("phones", len(P), "features", len(F), "nolang", sum(nolang.values()), dict(nolang.most_common(5)))
print("rare phones (<200 tokens):", [(k, v["tokens"], v["n_langs"]) for k, v in res["phones"].items() if v["tokens"] < 200][:80])
print("DONE")
