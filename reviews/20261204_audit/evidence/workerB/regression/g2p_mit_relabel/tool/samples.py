import json, random, collections, sys
src = sys.argv[1]; LANGS = {"zu","xh","sn","yo","ha","lg","rw","sw","am"}
by = collections.defaultdict(list); seen = set()
for line in open(src, encoding="utf-8"):
    r = json.loads(line); p = r["path"]
    if p in seen: continue
    seen.add(p); parts = p.split("/data/"); L = parts[1].split("/")[0].split(".")[0] if len(parts) > 1 else None
    if L in LANGS: by[L].append({"lang": L, "orthography": r.get("transcript_orig"), "old_label": r.get("transcript_prev"), "new_label": r["transcript"]})
random.seed(7)
for L, rows in by.items():
    with open(f"sample_{L}.jsonl", "w", encoding="utf-8") as f:
        for x in random.sample(rows, min(250, len(rows))): f.write(json.dumps(x, ensure_ascii=False) + "\n")
print({L: len(v) for L, v in by.items()})
