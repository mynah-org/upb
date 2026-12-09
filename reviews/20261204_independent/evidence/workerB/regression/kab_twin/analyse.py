#!/usr/bin/env python3
"""Summaries of tok_eval1/2.jsonl (ħ|h probe per token). Kabyle h items: words, speakers, paired base -> adapter;
replay languages: rate judged ħ for h per model (EXPLORATORY: probe validated on Kabyle speech only)."""
import collections, json, random, sys
from pathlib import Path
D = Path.home() / "fable-upb-staging/regression/kab_twin"
rd = lambda p: [json.loads(l) for l in open(p)]
t1, t2 = rd(D / "tok_eval1.jsonl"), rd(D / "tok_eval2.jsonl")
man = {}
for f in ("train.jsonl", "eval.jsonl"):
    for l in open(Path.home() / "fable-upb-staging/run/kab1b" / f): r = json.loads(l); man[r["filename"]] = r
def boot_items(rows, key=lambda t: (t["filename"], t["seed"]), B=2000, seed=7):
    by = collections.defaultdict(list)
    for t in rows: by[key(t)].append(t["judged_marked"])
    ks = list(by); rng = random.Random(seed); v = []
    if not ks: return None
    for _ in range(B):
        s = [rng.choice(ks) for _ in ks]; v.append(sum(sum(by[k]) for k in s) / sum(len(by[k]) for k in s))
    v.sort(); return [round(v[int(.025 * B)], 3), round(v[int(.975 * B) - 1], 3)]
def rate(rows): return round(sum(t["judged_marked"] for t in rows) / len(rows), 3) if rows else None
def mean(rows): return round(sum(t["score"] for t in rows) / len(rows), 3) if rows else None
out = {}
for name, T in (("eval1", t1), ("eval2", t2)):
    g = collections.defaultdict(list)
    for t in T: g[(t["model"], "kab" if t["language"] == "kab" else "replay", t["phone"])].append(t)
    for t in T:
        if t["language"] != "kab": g[(t["model"], "lang:" + t["language"], t["phone"])].append(t)
    out[name] = {"|".join(k): {"n_tokens": len(v), "n_items": len({(x["filename"], x["seed"]) for x in v}), "rate_judged_hbar": rate(v),
                               "ci95_item_boot": boot_items(v), "mean_score": mean(v)} for k, v in sorted(g.items())}
# Kabyle h: words / speakers / paired change
kh = [t for t in t1 if t["language"] == "kab" and t["phone"] == "h"]
real = [t for t in kh if t["model"] == "real_reference"]
words = collections.Counter(t["word"] for t in real); spk = collections.Counter(man.get(t["filename"], {}).get("speaker") for t in real)
pair = {}
for t in kh:
    if t["model"] == "real_reference": continue
    pair.setdefault((t["filename"], t["seed"], t["phone_index"]), {})[t["model"]] = t
realby = {(t["filename"], t["phone_index"]): t for t in real}
per_word = collections.defaultdict(lambda: collections.Counter())
rows = []
for (f, s, j), d in sorted(pair.items()):
    r = realby.get((f, j))
    w = (d.get("base") or d.get("lora4000"))["word"]
    rows.append({"filename": f, "seed": s, "word": w, "speaker": man.get(f, {}).get("speaker"), "text": man.get(f, {}).get("text"),
                 "real": None if r is None else round(r["score"], 2), **{m: round(d[m]["score"], 2) for m in d}})
    for m in d: per_word[w][m + "_marked"] += d[m]["judged_marked"]; per_word[w][m + "_n"] += 1
out["kab_h_real_words"] = words.most_common(); out["kab_h_real_speakers"] = len(spk); out["kab_h_real_top_speakers"] = spk.most_common(5)
out["kab_h_tokens_paired"] = rows
# leave-one-word-out sensitivity of the base->lora4000 rise
def rise(excl=None):
    b = [t for t in kh if t["model"] == "base" and t["word"] != excl]; l = [t for t in kh if t["model"] == "lora4000" and t["word"] != excl]
    return round(rate(l) - rate(b), 3), len(b)
out["kab_h_rise_all"] = rise()
out["kab_h_rise_leave_one_word_out"] = {w: rise(w) for w in words}
# paired transitions base -> lora4000
tr = collections.Counter()
for d in pair.values():
    if "base" in d and "lora4000" in d: tr[(d["base"]["judged_marked"], d["lora4000"]["judged_marked"])] += 1
out["kab_h_transitions_base_to_lora4000"] = {f"{a}->{b}": n for (a, b), n in tr.items()}
json.dump(out, open(D / "analysis.json", "w"), ensure_ascii=False, indent=1)
for name in ("eval1", "eval2"):
    print("==", name)
    for k, v in out[name].items():
        if k.split("|")[2] in ("h", "ħ"): print(f"  {k:<34} n={v["n_tokens"]:>4} items={v["n_items"]:>4} rate={v["rate_judged_hbar"]} {v["ci95_item_boot"]} mean_score={v["mean_score"]}")
print("kab h words (real ref):", out["kab_h_real_words"]); print("speakers", out["kab_h_real_speakers"], out["kab_h_real_top_speakers"])
print("rise all", out["kab_h_rise_all"]); print("LOWO", out["kab_h_rise_leave_one_word_out"]); print("transitions", out["kab_h_transitions_base_to_lora4000"])
for r in rows: print(r)
