import json, os, random, collections
H = os.path.expanduser; random.seed(7)
rows = [json.loads(l) for l in open(H("~/fable-upb-staging/data/r9pool7s/train.jsonl"))]
by = collections.defaultdict(list)
for r in rows: by[r["language"]].append(r)
pick = []
for l, v in sorted(by.items()): pick += random.sample(v, min(60, len(v)))
kab = [json.loads(l) for l in open(H("~/fable-upb-staging/run/kab1b/kab_train.jsonl"))]
pick_k = random.sample(kab, 60)
fr = [json.loads(l) for l in open(H("~/upb-runtime/exp/s1/fr_dose/R3.jsonl"))]
pick_f = random.sample(fr, 60)
out = H("~/upb-runtime/audit/train_tail_manifest.jsonl")
with open(out, "w") as f:
    for sysname, rs in (("anchor_training_pool", pick), ("kabyle_donor", pick_k), ("french_donor", pick_f)):
        for r in rs:
            a = r.get("audio")
            if a and os.path.exists(a):
                f.write(json.dumps({"item": r["filename"], "system": sysname, "seed": 0, "audio": a, "ipa": r["ipa"], "lang": r["language"]}, ensure_ascii=False) + "\n")
print(out, sum(1 for _ in open(out)))
