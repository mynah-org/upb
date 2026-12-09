import json, collections, sys, unicodedata
src = sys.argv[1]; L5 = {"zu","yo","ha","lg","rw"}; c = collections.defaultdict(collections.Counter); seen = set()
for line in open(src, encoding="utf-8"):
    r = json.loads(line); p = r["path"]
    if p in seen: continue
    seen.add(p); parts = p.split("/data/"); L = parts[1].split("/")[0] if len(parts) > 1 else None
    if L in L5 and r.get("transcript_orig"):
        for w in r["transcript_orig"].split():
            w = w.strip(".,;:!?\"“”()[]«»").lower()
            if w: c[L][unicodedata.normalize("NFC", w)] += 1
for L in L5:
    with open(f"words_{L}.tsv", "w", encoding="utf-8") as f:
        for w, n in c[L].most_common(5000): f.write(f"{w}\t{n}\n")
print({L: len(c[L]) for L in L5})
