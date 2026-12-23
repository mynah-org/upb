"""Census for D2B recognizer mapping: battery-pool phones -> corpus inventory.

Mapping rules (recognizer-side, recorded):
- strip length mark U+02D0 and palatalization U+02B2 from tokens
- split affricates tʃ/dʒ/ts/dz into consonant pairs
- ð -> d ; ʌ -> ɐ ; ɒ -> ɔ ; h -> drop
Reports coverage under battery abstain rules (unmapped / dropped /
bad-collapsed via stit map_phones with empty equiv) and writes
inventory_corpus.json (phones occurring in corpus targets only).

usage: python3 d2b_census.py <manifest> <battery_pool> <stit_src> <out_inventory>
"""
import json
import sys
from collections import Counter

sys.path.insert(0, sys.argv[3])
from stit.ctc_tail import expected_phones, map_phones  # noqa: E402

manifest_path, pool_path, out_inv = sys.argv[1], sys.argv[2], sys.argv[4]

SPLIT = {"tʃ": ["t", "ʃ"], "dʒ": ["d", "ʒ"], "ts": ["t", "s"], "dz": ["d", "z"]}
REPL = {"ð": "d", "ʌ": "ɐ", "ɒ": "ɔ"}


def map_phone(p):
    p = p.replace("ː", "").replace("ʲ", "")
    if p in SPLIT:
        return SPLIT[p]
    if p in REPL:
        return [REPL[p]]
    if p == "h":
        return []
    return [p] if p else []


def phones_of(ipa):
    return [p for w in ipa.split() for p in expected_phones(w)]


corpus_phones = set()
for line in open(manifest_path):
    r = json.loads(line)
    corpus_phones.update(phones_of(r["ipa"]))
vocab = {"<pad>": 0}
for i, p in enumerate(sorted(corpus_phones), start=1):
    vocab[p] = i

rows = [json.loads(l) for l in open(pool_path) if json.loads(l).get("language") == "pt"]
print(f"battery pt rows: {len(rows)}; corpus inventory: {len(corpus_phones)}")
unmapped_counter = Counter()
bad_collapsed_rows = 0
fully_ok = 0
for r in rows:
    raw = phones_of(r["ipa"])
    mapped_phones = []
    for p in raw:
        mapped_phones.extend(map_phone(p))
    mp = map_phones(mapped_phones, vocab, {"equiv": {}})
    if mp["unmapped"]:
        unmapped_counter.update(set(mp["unmapped"]))
        continue
    if mp.get("dropped") or mp.get("collapsed"):
        bad_collapsed_rows += 1
        continue
    if not mp["ids"]:
        continue
    fully_ok += 1
print(f"fully mapped (strict rules): {fully_ok}/{len(rows)}")
print(f"rows abstaining on collapsed/dropped: {bad_collapsed_rows}")
print(f"unmapped phones: {dict(unmapped_counter.most_common(20))}")
# untrained check: battery mapped phones not in corpus inventory
raw_all = Counter()
for r in rows:
    for p in phones_of(r["ipa"]):
        raw_all.update(map_phone(p))
outside = {p: c for p, c in raw_all.items() if p not in corpus_phones}
print(f"mapped battery phones outside corpus inventory: {outside}")
json.dump({"phones": sorted(corpus_phones), "n": len(corpus_phones)},
          open(out_inv, "w"), ensure_ascii=False, indent=1)
print("WROTE", out_inv)
print("DONE")
