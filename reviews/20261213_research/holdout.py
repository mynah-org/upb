# Candidate held-out phones for a VALID composition test in the anchor's seven languages (text only, CPU):
# every pair and triple of the phone's feature values must be carried by other trained phones (hosts), in at least two languages; report the rows lost.
import json, os, sys, collections, itertools
sys.path.insert(0, os.path.expanduser("~/upb"))
from upbn import phonetics_v2 as P
H = os.path.expanduser; cfg = P.SegmenterConfig(stress="attach", feature_version=2)
key = lambda s: "".join(c for c in s if c not in P.STRESS); SKIP = ("stress", "word", "bound", "unknown", "punct", "tone", "is_consonant", "is_vowel")
def fset(t):
    v = P.segment_feature_vector(t, version=2); return frozenset(n for n, x in zip(P.FEATURE_NAMES, v) if x > 0 and not any(k in n for k in SKIP))
cnt = collections.defaultdict(collections.Counter); rows_with = collections.defaultdict(collections.Counter); nrows = collections.Counter()
for l in open(H("~/fable-upb-staging/data/r9pool7s/train.jsonl")):
    r = json.loads(l); L = r["language"]; nrows[L] += 1; seen = set()
    for w in r["ipa"].split():
        for x in P.segment_word(w, cfg):
            k = key(x)
            if P._parse_segment(k, 2).bases: cnt[L][k] += 1; seen.add(k)
    for k in seen: rows_with[L][k] += 1
tot = collections.Counter()
for L in cnt: tot.update(cnt[L])
types = [t for t, n in tot.items() if n >= 30]; F = {t: fset(t) for t in types}; langs_of = {t: {L for L in cnt if cnt[L][t] >= 20} for t in types}
out = []
for t in types:
    f = F[t]
    if len(f) < 3: continue
    others = [u for u in types if u != t and u.rstrip("ː") != t.rstrip("ː")]
    def support(sub):
        hs = [u for u in others if set(sub) <= F[u]]; w = [tot[u] for u in hs]; s = sum(w)
        neff = (s * s / sum(x * x for x in w)) if w else 0; ls = set().union(*(langs_of[u] for u in hs)) if hs else set()
        return len(hs), neff, len(ls)
    pr = [support(p) for p in itertools.combinations(sorted(f), 2)]; tr = [support(p) for p in itertools.combinations(sorted(f), 3)]
    worst_p = min(pr, key=lambda x: (x[1], x[2])); worst_t = min(tr, key=lambda x: (x[1], x[2])) if tr else (9, 9, 9)
    loss = {L: rows_with[L][t] / nrows[L] for L in cnt if rows_with[L][t]}
    out.append((t, tot[t], len(f), worst_p, worst_t, max(loss.values()), loss))
ok = [o for o in out if o[3][1] >= 2 and o[3][2] >= 2 and o[4][1] >= 2 and o[4][2] >= 2]
print("trained types with at least three feature values:", len(out), "| all pairs AND triples carried by an effective number of other hosts of at least 2, in at least 2 languages:", len(ok))
cons = lambda t: "manner" in " ".join(F[t])
print("-- VALID candidates, obstruents and other consonants first (type, tokens, worst pair: hosts / effective hosts / languages, worst triple, largest share of a language's rows lost)")
for o in sorted(ok, key=lambda o: (not cons(o[0]), o[5])):
    print("   %-4s n=%6d | pair %d / %.1f / %d | triple %d / %.1f / %d | rows lost up to %.0f %% (%s)" % (o[0], o[1], *o[3], *o[4], 100 * o[5], " ".join("%s %.0f%%" % (L, 100 * v) for L, v in sorted(o[6].items()))))
print("-- frequent consonants that are NOT valid (a pair or triple has no balanced support): first 14")
for o in sorted([o for o in out if o not in ok and cons(o[0])], key=lambda o: -o[1])[:14]:
    print("   %-4s n=%6d | worst pair %d / %.1f / %d | worst triple %d / %.1f / %d" % (o[0], o[1], *o[3], *o[4]))
