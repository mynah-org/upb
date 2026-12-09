#!/usr/bin/env python3
"""h / ħ token exposure in run/kab1b (fed rows, never-fed Kabyle rows, replay rows) and in the eval roles. CPU, read-only."""
import collections, json, sys
from pathlib import Path
H = Path.home()
sys.path.insert(0, str(H / "stit-integration/src"))
from stit.ctc_tail import expected_phones
R = H / "fable-upb-staging/run/kab1b"
plan = json.load(open(R / "plan.json"))
man = {}
for f in ("train.jsonl", "eval.jsonl"):
    for l in open(R / f, encoding="utf-8"):
        r = json.loads(l); man[r["filename"]] = r
role_of = {}
for k, v in plan["roles"].items():
    for it in v: role_of.setdefault(it["filename"], k)
SYMS = ("h", "ħ", "χ", "ʕ")
def count(r):
    c = collections.Counter(); words = collections.Counter(); unflag = collections.Counter()
    fl = r.get("ipa_flags")
    for wi, w in enumerate(r["ipa"].split()):
        ph = expected_phones(w)
        f = fl[wi] if fl is not None and wi < len(fl) and len(fl[wi]) == len(ph) else None
        for j, p in enumerate(ph):
            s = p.replace("ː", "")
            if s in SYMS:
                c[s] += 1
                if s == "h": words[w] += 1
                if f is None or f[j] in ("", "q_voicing"): unflag[s] += 1
    return c, words, unflag
out = {}
grp = collections.defaultdict(lambda: {"rows": 0, "rows_with_h": 0, "tok": collections.Counter(), "unflagged": collections.Counter(), "h_words": collections.Counter(), "h_speakers": collections.Counter(), "hours": 0.0, "hours_with_h": 0.0})
for fn, r in man.items():
    role = role_of.get(fn)
    if r["language"] == "kab":
        g = ("kab", role or ("kab_train_not_fed" if fn in {l for l in []} else None))
        if role is None:
            role = "kab_not_in_plan"
    key = (r["language"] if r["language"] != "kab" else "kab") + "|" + (role or "not_in_plan")
    c, words, unflag = count(r)
    d = grp[key]; d["rows"] += 1; d["tok"].update(c); d["unflagged"].update(unflag); d["h_words"].update(words)
    d["hours"] += r.get("duration", 0) / 3600
    if c["h"]:
        d["rows_with_h"] += 1; d["h_speakers"][r.get("speaker")] += c["h"]; d["hours_with_h"] += r.get("duration", 0) / 3600
summ = {}
for k in sorted(grp):
    d = grp[k]
    summ[k] = {"rows": d["rows"], "rows_with_h": d["rows_with_h"], "hours": round(d["hours"], 2), "hours_with_h": round(d["hours_with_h"], 2),
               "tokens": dict(d["tok"]), "unflagged_tokens": dict(d["unflagged"]), "h_top_words": d["h_words"].most_common(12),
               "h_n_word_types": len(d["h_words"]), "h_n_speakers": len(d["h_speakers"]), "h_top_speakers": d["h_speakers"].most_common(5)}
json.dump(summ, open(H / "fable-upb-staging/regression/kab_twin/exposure_kab1b.json", "w"), ensure_ascii=False, indent=1)
for k, v in summ.items():
    if "kab|" in k or v["tokens"].get("h"):
        print(k, v["rows"], "rows_with_h", v["rows_with_h"], "h", v["tokens"].get("h", 0), "ħ", v["tokens"].get("ħ", 0), "h_unfl", v["unflagged_tokens"].get("h", 0), "types", v["h_n_word_types"], "spk", v["h_n_speakers"], v["h_top_words"][:6])
