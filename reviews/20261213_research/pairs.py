# Confound audit: which PAIRS of feature values has the training design never shown together? (text only, CPU)
import json, os, sys, collections, itertools
sys.path.insert(0, os.path.expanduser("~/upb"))
from upbn import phonetics_v2 as P
H = os.path.expanduser; cfg = P.SegmenterConfig(stress="attach", feature_version=2); MIN = 30
key = lambda s: "".join(c for c in s if c not in P.STRESS)
SKIP = ("stress", "word", "bound", "unknown", "punct", "tone")
def fset(t):
    v = P.segment_feature_vector(t, version=2); return frozenset(n for n, x in zip(P.FEATURE_NAMES, v) if x > 0 and not any(k in n for k in SKIP))
T = collections.defaultdict(collections.Counter)
def add(path, cap=10**9):
    n = collections.Counter()
    for l in open(H(path)):
        r = json.loads(l); L = r["language"]
        if n[L] >= cap: continue
        n[L] += 1
        for w in r["ipa"].split():
            for x in P.segment_word(w, cfg):
                k = key(x)
                if P._parse_segment(k, 2).bases: T[L][k] += 1
add("~/fable-upb-staging/data/mls23/train.jsonl", 1200); add("~/fable-upb-staging/run/kab1b/kab_train.jsonl", 1200)
G1 = collections.Counter()
for l in open(H("~/fable-upb-staging/data/r9pool7s/train.jsonl")):
    for w in json.loads(l)["ipa"].split():
        for x in P.segment_word(w, cfg):
            k = key(x)
            if P._parse_segment(k, 2).bases: G1[k] += 1
F = {}
def pairs_of(types):
    hosts = collections.defaultdict(set)
    for t in types:
        f = F.setdefault(t, fset(t))
        for a, b in itertools.combinations(sorted(f), 2): hosts[(a, b)].add(t)
    return hosts
g1_types = [t for t, n in G1.items() if n >= MIN]; cov = pairs_of(g1_types)
print("anchor design: types", len(g1_types), "| feature-value pairs seen together on at least one host:", len(cov), "| on only ONE host:", sum(1 for v in cov.values() if len(v) == 1))
zs = json.load(open(H("~/upb-runtime/exp/zs1/inventory.json")))["summary"]; unseen = collections.Counter()
for L, d in zs.items():
    for cl in ("C_types", "F_types"):
        for t, n in d[cl].items(): unseen[t] += n
print("unseen types of the zero-shot panel: the pairs of their feature values that the anchor never saw together (prediction: one member of such a pair is lost or eroded)")
for t, n in unseen.most_common(22):
    f = F.setdefault(t, fset(t)); allp = list(itertools.combinations(sorted(f), 2)); miss = [p for p in allp if p not in cov]; single = [p for p in allp if p in cov and len(cov[p]) == 1]
    never = sorted({x for x in f if not any(x in F[u] for u in g1_types)})
    print("  %-4s n=%4d | pairs %2d, never together %2d, on one host only %2d | %s%s" % (t, n, len(allp), len(miss), len(single), "; ".join("%s+%s" % p for p in miss[:4]), ("  || values never trained: " + ",".join(never)) if never else ""))
# selection: fewest uncovered pairs (weighted by token mass in the languages NOT selected)
LANGS = sorted(T); types_of = {L: [t for t, n in T[L].items() if n >= MIN] for L in LANGS}
for L in LANGS:
    for t in T[L]: F.setdefault(t, fset(t))
mass = {L: collections.Counter() for L in LANGS}
for L in LANGS:
    for t, n in T[L].items():
        for p in itertools.combinations(sorted(F[t]), 2): mass[L][p] += n
def score(S):
    c = set(pairs_of([t for L in S for t in types_of[L]])); out = []
    for L in LANGS:
        if L in S: continue
        tot = sum(mass[L].values()); out.append(sum(n for p, n in mass[L].items() if p not in c) / max(tot, 1))
    return sum(out) / max(len(out), 1), max(out) if out else 0, len(c)
cur = {"cs", "en", "hi", "it", "sw", "xh", "yo"}; m, w, k = score(cur); print("current seven: uncovered pair mass in the other languages mean %.4f worst %.4f | pairs covered %d" % (m, w, k))
S = set()
for i in range(1, 11):
    b = min((L for L in LANGS if L not in S), key=lambda L: (lambda r: (r[0] + 0.25 * r[1]))(score(S | {L}))); S.add(b); m, w, k = score(S)
    print("greedy %2d +%-3s uncovered pair mass mean %.4f worst %.4f | pairs covered %d" % (i, b, m, w, k))
