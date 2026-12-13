# Language selection as a weighted set cover over the 23-language pool (+ Kabyle): text only, EXPLORATORY.
import json, os, sys, collections, itertools
sys.path.insert(0, os.path.expanduser("~/upb"))
from upbn import phonetics_v2 as P
H = os.path.expanduser; cfg = P.SegmenterConfig(); MIN_T, MIN_B = 30, 5
key = lambda s: "".join(c for c in s if c not in P.STRESS)
fcache = {}
def feats(s):
    if s not in fcache: fcache[s] = frozenset(i for i, x in enumerate(P.segment_feature_vector(s)) if x > 0)
    return fcache[s]
T = collections.defaultdict(collections.Counter); B = collections.defaultdict(collections.Counter)
def add(path, cap=1200):
    n = collections.Counter()
    for l in open(H(path)):
        r = json.loads(l); L = r["language"]
        if n[L] >= cap: continue
        n[L] += 1
        for w in r["ipa"].split():
            k = [key(x) for x in P.segment_word(w, cfg) if P._parse_segment(x).bases]
            T[L].update(k); B[L].update(zip(k, k[1:]))
add("~/fable-upb-staging/data/mls23/train.jsonl"); add("~/fable-upb-staging/run/kab1b/kab_train.jsonl")
for l in ("xh",):  # the pool of the anchor has more rows of some languages
    pass
LANGS = sorted(T); print("languages", len(LANGS), {L: sum(T[L].values()) for L in LANGS})
inv = {L: {t for t, c in T[L].items() if c >= MIN_T} for L in LANGS}
big = {L: {b for b, c in B[L].items() if c >= MIN_B} for L in LANGS}
def cover(S):
    types = set().union(*(inv[L] for L in S)) if S else set(); fe = set().union(*(feats(t) for t in types)) if types else set()
    bg = set().union(*(big[L] for L in S)) if S else set(); out = {}
    for L in LANGS:
        if L in S: continue
        n = sum(T[L].values()); s = sum(c for t, c in T[L].items() if t in types); c_ = sum(c for t, c in T[L].items() if t not in types and feats(t) <= fe)
        nb = sum(B[L].values()); sb = sum(c for b, c in B[L].items() if b in bg)
        out[L] = (s / n, c_ / n, 1 - (s + c_) / n, sb / max(nb, 1))
    return out
def summ(S, name):
    o = cover(S); v = sorted(o.items(), key=lambda x: x[1][0])
    m = lambda i: sum(x[i] for x in o.values()) / len(o)
    print("%-34s seen mean %.3f min %.3f (%s) | new comb. %.3f | new feature %.3f | bigrams seen %.3f | worst three: %s" % (name, m(0), v[0][1][0], v[0][0], m(1), m(2), m(3), " ".join("%s %.2f" % (a, b[0]) for a, b in v[:3])))
    return m(0)
summ({"cs", "en", "hi", "it", "sw", "xh", "yo"}, "current seven")
S = set()
for k in range(1, 13):
    best = max((L for L in LANGS if L not in S), key=lambda L: (lambda o: (sum(x[0] for x in o.values()) / max(len(o), 1) + 0.25 * min((x[0] for x in o.values()), default=1), sum(x[3] for x in o.values())))(cover(S | {L})))
    S.add(best); summ(S, "greedy %2d: +%s" % (k, best))
# which types remain uncovered after 7 greedy languages, by token mass
S7 = set(); 
