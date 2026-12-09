#!/usr/bin/env python3
"""Reader-disjoint MLS manifests for seven languages from the base model's own training manifest (speaker ids from MLS file names)."""
import collections, hashlib, json, os, re, sys
src = os.path.expanduser("~/frankenstein-lab/phon/v3_060/v3a_train_ipa.jsonl"); out = sys.argv[1]
LANG = {"mls_itv": "it", "mls_esv": "es", "mls_frv": "fr", "mls_dev": "de", "recipe_eu/data/nl": "nl", "recipe_eu/data/pt": "pt", "recipe_eu/data/pl": "pl"}
TRAIN, DEV, TEST, PER_SPK = 600, 60, 100, 30
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
by = collections.defaultdict(lambda: collections.defaultdict(list))
for line in open(src):
    r = json.loads(line)
    m = re.search(r"/(mls_\w+|recipe_eu/data/(?:nl|pt|pl))/audio/((\d+)_\d+_\d+)\.flac$", r["path"])
    if not m or not (3.0 <= float(r["duration"]) <= 20.0) or not os.path.exists(r["path"]): continue
    lang = LANG[m.group(1)]
    by[lang][m.group(3)].append({"filename": m.group(2), "audio": r["path"], "ipa": r["transcript"], "language": lang,
                                 "speaker": f"{lang}-{m.group(3)}", "duration": float(r["duration"])})
splits = collections.defaultdict(list); report = {}
for lang, spk in sorted(by.items()):
    order = sorted((s for s in spk if len(spk[s]) >= 2), key=lambda s: h(lang + s))
    n_te = 5 if len(order) >= 20 else 2; n_de = 5 if len(order) >= 20 else 2
    groups = {"test": order[:n_te], "dev": order[n_te:n_te + n_de], "train": order[n_te + n_de:]}
    report[lang] = {}
    for name, want in (("test", TEST), ("dev", DEV), ("train", TRAIN)):
        rows, k = [], 0
        pools = {s: sorted(spk[s], key=lambda r: h(r["filename"])) for s in groups[name]}
        while len(rows) < want and any(len(p) > k for p in pools.values()) and k < (PER_SPK if name == "train" else 40):
            for s in groups[name]:
                if len(pools[s]) > k and len(rows) < want: rows.append(pools[s][k])
            k += 1
        splits[name] += rows; report[lang][name] = {"rows": len(rows), "speakers": len({r["speaker"] for r in rows})}
os.makedirs(out, exist_ok=True)
for name, rows in splits.items():
    open(f"{out}/{name}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
tr = {r["speaker"] for r in splits["train"]}
assert not tr & {r["speaker"] for r in splits["test"] + splits["dev"]}
json.dump(report, open(f"{out}/manifest_report.json", "w"), indent=1); print(json.dumps(report))
