#!/usr/bin/env python3
"""Exposure audit of a segment in training manifests (pure reading): how often the segment, or an equivalent
spelling of it, occurs in the IPA of each manifest, per language. Equivalents of a pharyngealised / emphatic
consonant X: X + ˤ (U+02E4), X + ˁ (U+02C1), X + ˠ (velarised), X + combining tilde overlay (U+0334), X + combining
dot below (U+0323), and the retracted-tongue-root mark (U+0319). Also counted: any pharyngealisation mark on any
base (the feature itself), and the plain base.
usage: exposure_audit.py BASE OUT.json NAME=MANIFEST.jsonl [...]      e.g. BASE = z"""
import json
import sys
import unicodedata
from collections import Counter, defaultdict

MARKS = {"ˤ": "U+02E4 pharyngealised", "ˁ": "U+02C1 reversed glottal stop modifier", "ˠ": "U+02E0 velarised", "̴": "U+0334 tilde overlay",
         "̣": "U+0323 dot below", "̙": "U+0319 retracted tongue root"}


def scan(rows, base):
    out = defaultdict(lambda: {"rows": 0, "rows_with_equivalent": 0, "equivalent_tokens": Counter(), "any_mark_tokens": Counter(), "plain_base_tokens": 0, "field": Counter()})
    for r in rows:
        ipa = None
        for f in ("ipa", "phonemes", "ipa_g2p"):
            if r.get(f):
                ipa, field = unicodedata.normalize("NFD", str(r[f])), f
                break
        lang = str(r.get("language", "?"))
        o = out[lang]; o["rows"] += 1
        if ipa is None:
            o["field"]["none"] += 1
            continue
        o["field"][field] += 1
        hit = False
        for i, ch in enumerate(ipa):
            if ch in MARKS:
                o["any_mark_tokens"][MARKS[ch]] += 1
                j = i - 1
                while j >= 0 and (unicodedata.combining(ipa[j]) or ipa[j] in MARKS or ipa[j] == "ː"):
                    j -= 1
                if j >= 0 and ipa[j] == base:
                    o["equivalent_tokens"][base + ch] += 1; hit = True
            elif ch == base:
                nxt = ipa[i + 1:i + 3]
                if not any(m in nxt for m in MARKS):
                    o["plain_base_tokens"] += 1
        o["rows_with_equivalent"] += hit
    return {k: {**v, "equivalent_tokens": dict(v["equivalent_tokens"]), "any_mark_tokens": dict(v["any_mark_tokens"]), "field": dict(v["field"])} for k, v in sorted(out.items())}


def main(argv):
    base, out = argv[0], argv[1]
    res = {}
    for spec in argv[2:]:
        name, path = spec.split("=", 1)
        rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
        res[name] = {"manifest": path, "rows": len(rows), "by_language": scan(rows, base)}
        tot = Counter(); marks = Counter()
        for v in res[name]["by_language"].values():
            tot.update(v["equivalent_tokens"]); marks.update(v["any_mark_tokens"])
        print(name, len(rows), "rows; equivalents of", base, dict(tot), "; any mark", dict(marks))
    json.dump({"base": base, "manifests": res}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
