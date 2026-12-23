"""Phase-0 autopsy v2: correct phone tokenization via stit.ctc_tail
(expected_phones/map_phones, same as the battery). Stratifies REAL
false-negatives and DROP_LAST1 false-completes by LAST-PHONE class;
lists the true blocking phones for abstained rows; REAL vs LAST2
per-item disagreements. Descriptive only, tau fixed from v3.

usage: d2_autopsy2.py <v3_out.json> <pool.jsonl> <stit_src>
"""
import json
import sys
from collections import Counter

sys.path.insert(0, sys.argv[3])
from stit.ctc_tail import expected_phones, map_phones  # noqa: E402

TAU = 0.09107422483870965
EQUIV = {"ũ": "u"}  # placeholder replaced below by battery rule inspection

v3 = json.load(open(sys.argv[1]))
pool = {}
for line in open(sys.argv[2]):
    r = json.loads(line)
    if r.get("language") == "pt":
        pool[r["filename"]] = r

rows = v3["items"]
by_fl = {(r["filename"], r["label"]): r for r in rows}
files = sorted({r["filename"] for r in rows})


def phones_of(fn):
    r = pool.get(fn)
    if not r:
        return []
    return [p for w in (r.get("ipa") or "").split() for p in expected_phones(w)]


def last_class(fn):
    ph = phones_of(fn)
    if not ph:
        return "unknown"
    tok = ph[-1]
    if "̃" in tok:
        return "nasal_vowel"
    b = tok[0]
    if b in "aeiouɨɪʊəɐɔɛɑɒ":
        return "oral_vowel"
    if b in "ptkbdgfsʃʒxθð":
        return "obstruent"
    if b in "mnavwɲŋj":
        return "nasal_glide"
    if b in "lrɾɹʁʎɾ":
        return "liquid_rhotic"
    return "other"


def strat(label, pred):
    c, n = Counter(), 0
    for fn in files:
        r = by_fl.get((fn, label))
        if r and r["status"] == "measured" and pred(r):
            n += 1
            c[last_class(fn)] += 1
    return n, dict(c)


n_fn, c_fn = strat("COMPLETE_REAL", lambda r: r["p_complete"] < TAU)
n_tot, c_tot = strat("COMPLETE_REAL", lambda r: True)
print(f"REAL measured={n_tot} false-negatives={n_fn} rate={n_fn/max(n_tot,1):.3f}")
print(f"  by last-phone class: {c_fn}")
comp = Counter(last_class(fn) for fn in files
               if by_fl.get((fn, "COMPLETE_REAL"), {}).get("status") == "measured")
print(f"  class composition (measured REAL): {dict(comp)}")

n_fp, c_fp = strat("DROP_LAST1", lambda r: r["p_complete"] >= TAU)
n_dtot, _ = strat("DROP_LAST1", lambda r: True)
print(f"DROP_LAST1 measured={n_dtot} false-completes={n_fp} rate={n_fp/max(n_dtot,1):.3f}")
print(f"  by last-phone class: {c_fp}")

print("\nlast-phone inventory (REAL measured):")
inv = Counter()
for fn in files:
    ph = phones_of(fn)
    if ph and by_fl.get((fn, "COMPLETE_REAL"), {}).get("status") == "measured":
        inv[ph[-1]] += 1
print(" ", dict(inv.most_common(15)))

abstain = sorted({r["filename"] for r in rows if r["status"] != "measured"})
print(f"\nabstained={len(abstain)}")
for fn in abstain:
    ph = phones_of(fn)
    last = ph[-1] if ph else None
    print(f"  {fn} last_phone={last!r} n_phones={len(ph)}")

drift = [fn for fn in files
         if (r := by_fl.get((fn, "COMPLETE_REAL"))) and r["status"] == "measured"
         and (l2 := by_fl.get((fn, "LAST2"))) and l2["status"] == "measured"
         and r["p_complete"] < TAU <= l2["p_complete"]]
print(f"\nREAL<tau<=LAST2 disagreements: {len(drift)}")
print("  by last-phone class:", dict(Counter(last_class(f) for f in drift)))
lens = [by_fl[(f, "COMPLETE_REAL")].get("n_phones") for f in drift]
lens = [x for x in lens if x]
if lens:
    lens.sort()
    print(f"  n_phones median={lens[len(lens)//2]} min={lens[0]} max={lens[-1]}")
print("DONE")
