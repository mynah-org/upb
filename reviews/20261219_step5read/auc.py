import json, sys
def auc(pos, neg):
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else (0.5 if p == n else 0.0)
    return w / (len(pos) * len(neg))
for label, path in [("A1", "/tmp/step5probe/scored_a1ar500/tokens.jsonl"), ("A2", "/tmp/step5probe/scored_a2ar500/tokens.jsonl"), ("ARFS0", "/tmp/step4probe/scored_arfs0/tokens.jsonl")]:
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r.get("source") == "cv17"]
    for pair in ["q|k", "ʕ|ħ"]:
        pos = [r["score"] for r in rows if r["pair"] == pair and r["member"] == "marked"]
        neg = [r["score"] for r in rows if r["pair"] == pair and r["member"] == "plain"]
        print(label, pair, "AUC", round(auc(pos, neg), 3), "n_pos", len(pos), "n_neg", len(neg))
