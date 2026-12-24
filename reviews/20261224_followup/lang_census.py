"""A0 census (Neon P0.4ii): lv60 map_phones coverage + final-phone salience
per language, reusing the exact D2 v3 mapping rules (MAP_EQUIV + _bad_collapsed).

usage: python3 lang_census.py <stit_src> <lv60_vocab.json> <manifest.jsonl> [<manifest>...]
Manifests may repeat; rows grouped by their \"language\" field.
"""
import json
import sys
from collections import Counter

sys.path.insert(0, sys.argv[1])
from stit.ctc_tail import expected_phones, map_phones  # noqa: E402

vocab = {k: int(v) for k, v in json.load(open(sys.argv[2])).items()}
MAP_CFG = {"equiv": {"ʊ̃": "ʊ"}}
REDUCED = {"ɐ", "ə", "ʊ", "ɨ", "ɘ", "ɵ", "ɚ"}
NASAL = {"ã", "ẽ", "ĩ", "õ", "ũ", "ɐ̃", "ə̃", "ʊ̃", "ɨ̃"}


def bad_collapsed(mapped):
    out = []
    for c in mapped.get("collapsed") or []:
        if len(c) >= 3 and c[0] == "ʊ̃" and c[2] == "equiv":
            continue
        out.append(tuple(c))
    return out


stats = {}
for path in sys.argv[3:]:
    for line in open(path):
        r = json.loads(line)
        lang = r.get("language") or "?"
        phones = [p for w in str(r.get("ipa") or "").split() for p in expected_phones(w)]
        s = stats.setdefault(lang, {"n": 0, "measured": 0, "unmapped": Counter(),
                                    "badcoll": Counter(), "finals": Counter(), "nphones": []})
        s["n"] += 1
        if phones:
            s["finals"][phones[-1]] += 1
            s["nphones"].append(len(phones))
        mapped = map_phones(phones, vocab, MAP_CFG) if phones else None
        ok = bool(phones) and mapped is not None and not mapped["unmapped"] \
            and not mapped.get("dropped") and not bad_collapsed(mapped) and mapped["ids"]
        if ok:
            s["measured"] += 1
        else:
            if mapped:
                for p in mapped["unmapped"]:
                    s["unmapped"][p] += 1
                for c in bad_collapsed(mapped):
                    s["badcoll"][repr(c)] += 1
            elif not phones:
                s["unmapped"]["<no_phones>"] += 1

for lang in sorted(stats):
    s = stats[lang]
    n = s["n"]
    fin = s["finals"]
    red = sum(c for p, c in fin.items() if p in REDUCED)
    nas = sum(c for p, c in fin.items() if p in NASAL)
    import statistics
    med = statistics.median(s["nphones"]) if s["nphones"] else 0
    print(f"{lang}: n={n} measured={s['measured']} ({s['measured']/max(n,1):.1%}) "
          f"median_phones={med:.0f} final_reduced={red/max(n,1):.1%} final_nasal={nas/max(n,1):.1%}")
    print(f"  top finals: {fin.most_common(8)}")
    if s["unmapped"]:
        print(f"  unmapped: {s['unmapped'].most_common(8)}")
    if s["badcoll"]:
        print(f"  bad_collapsed: {s['badcoll'].most_common(5)}")
print("DONE")
