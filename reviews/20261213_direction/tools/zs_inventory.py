# Zero-shot probe ZS1: phone inventory of the anchor's training pool against held-out languages (CPU, text only).
import json, os, sys, collections
sys.path.insert(0, os.path.expanduser("~/upb"))
from upbn import phonetics_v2 as P
H = os.path.expanduser
cfg = P.SegmenterConfig()
def segs(ipa):
    out = []
    for w in ipa.split():
        s = [x for x in P.segment_word(w, cfg) if not set(P._parse_segment(x).flags) >= {"_punct"} and P._parse_segment(x).bases]
        out.append(s)
    return out
def key(s):  # segment type without stress
    return "".join(c for c in s if c not in P.STRESS)
def feats(s):
    v = P.segment_feature_vector(s); return frozenset(i for i, x in enumerate(v) if x > 0)
train = [json.loads(l) for l in open(H("~/fable-upb-staging/data/r9pool7s/train.jsonl"))]
TR = {r["language"] for r in train}
inv = collections.Counter(); big = set(); fe = set(); tfn = {r["filename"] for r in train}
for r in train:
    for w in segs(r["ipa"]):
        k = [key(x) for x in w]
        inv.update(k); big.update(zip(k, k[1:]))
for s in inv: fe |= feats(s)
dev = [json.loads(l) for l in open(H("~/fable-upb-staging/data/mls23clean/dev.jsonl"))]
print("training languages", sorted(TR), "segment types", len(inv), "bigrams", len(big), "active features", len(fe), "of", P.FEATURE_DIM)
print("dev rows also in training:", sum(r["filename"] in tfn for r in dev))
os.makedirs(H("~/upb-runtime/exp/zs1"), exist_ok=True)
rows = []; summ = {}
for lang in sorted({r["language"] for r in dev}):
    c = collections.Counter(); types = collections.defaultdict(collections.Counter); nb = ub = 0
    for r in dev:
        if r["language"] != lang: continue
        ann = []
        for w in segs(r["ipa"]):
            k = [key(x) for x in w]
            for x in k:
                cl = "S" if x in inv else ("C" if feats(x) <= fe else "F")
                c[cl] += 1; types[cl][x] += 1; ann.append([x, cl])
            for b in zip(k, k[1:]):
                nb += 1; ub += b not in big
        rows.append({**{f: r[f] for f in ("filename", "audio", "ipa", "language", "prompt_audio", "duration", "speaker") if f in r}, "zs_classes": ann})
    n = sum(c.values())
    summ[lang] = {"seen_language": lang in TR, "phones": n, "S": c["S"], "C": c["C"], "F": c["F"], "unseen_bigram_share": round(ub / max(nb, 1), 3),
                  "C_types": dict(types["C"].most_common(12)), "F_types": dict(types["F"].most_common(12))}
    print(lang, "*" if lang in TR else " ", "phones", n, "S %.3f C %.3f F %.3f" % (c["S"]/n, c["C"]/n, c["F"]/n), "unseen bigrams %.3f" % (ub/max(nb,1)), "| C:", " ".join(f"{k}:{v}" for k, v in types["C"].most_common(8)), "| F:", " ".join(f"{k}:{v}" for k, v in types["F"].most_common(6)))
with open(H("~/upb-runtime/exp/zs1/panel.jsonl"), "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump({"training_languages": sorted(TR), "segment_types": len(inv), "summary": summ}, open(H("~/upb-runtime/exp/zs1/inventory.json"), "w"), indent=1, ensure_ascii=False)
print("panel rows", len(rows))
