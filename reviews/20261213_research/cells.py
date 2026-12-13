# Unseen phones one feature flip away from a trained phone, with every pair of their feature values seen on other trained phones (text only, CPU).
import json, os, sys, collections, itertools
sys.path.insert(0, os.path.expanduser("~/upb"))
from upbn import phonetics_v2 as P
H = os.path.expanduser; cfg = P.SegmenterConfig(stress="attach", feature_version=2)
key = lambda s: "".join(c for c in s if c not in P.STRESS); SKIP = ("stress", "word", "bound", "unknown", "punct", "tone", "is_consonant", "is_vowel")
def fset(t):
    v = P.segment_feature_vector(t, version=2); return frozenset(n for n, x in zip(P.FEATURE_NAMES, v) if x > 0 and not any(k in n for k in SKIP))
tot = collections.Counter(); langs = collections.defaultdict(set)
for l in open(H("~/fable-upb-staging/data/r9pool7s/train.jsonl")):
    r = json.loads(l)
    for w in r["ipa"].split():
        for x in P.segment_word(w, cfg):
            k = key(x)
            if P._parse_segment(k, 2).bases: tot[k] += 1; langs[k].add(r["language"])
types = [t for t, n in tot.items() if n >= 30]; F = {t: fset(t) for t in types}; seen_sets = {F[t] for t in types}
out = []
for b in P.BASES:
    if b in tot and tot[b] >= 30: continue
    f = fset(b)
    if len(f) < 2 or f in seen_sets: continue
    if not all(any(x in F[u] for u in types) for x in f): continue          # every feature value trained somewhere
    pr = []
    for p in itertools.combinations(sorted(f), 2):
        hs = [u for u in types if set(p) <= F[u]]; w = [tot[u] for u in hs]; s = sum(w)
        pr.append((len(hs), (s * s / sum(x * x for x in w)) if w else 0.0, len(set().union(*(langs[u] for u in hs))) if hs else 0, p))
    worst = min(pr, key=lambda x: (x[0], x[1]))
    nb = sorted(((len(f ^ F[u]), -tot[u], u) for u in types))[:3]
    out.append((worst[0], worst[1], b, sorted(f), worst, [(u, d) for d, _, u in nb], tot.get(b, 0)))
print("unseen base phones whose every feature value is trained:", len(out))
for tag, sel in (("ALL PAIRS on at least two other trained phones (valid zero-shot composition cells for G1)", [o for o in out if o[0] >= 2]), ("a pair on ONE host only", [o for o in out if o[0] == 1]), ("a pair NEVER seen together", [o for o in out if o[0] == 0])):
    print("--", tag, len(sel))
    for o in sorted(sel, key=lambda o: (-o[0], -o[1]))[:26]:
        print("   %-3s %-58s weakest pair: %d hosts, effective %.1f, %d languages (%s) | nearest trained: %s" % (o[2], ",".join(x.replace("manner_", "").replace("place_", "") for x in o[3])[:58], o[4][0], o[4][1], o[4][2], "+".join(x.replace("manner_", "").replace("place_", "") for x in o[4][3]), " ".join("%s(%d)" % (u, d) for u, d in o[5])))
