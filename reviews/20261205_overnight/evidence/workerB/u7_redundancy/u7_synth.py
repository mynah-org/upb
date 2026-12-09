"""U7 readout smoke data (CPU): synthetic panel scores and in-language tokens with PLANTED effects, so the readout's
decision branches can be checked before any generation. Scenario 'redundancy': host-voice q hit a .15, b .45, c .15, d .20,
base .05; Kabyle in-donor d ≈ .6 for every arm. Scenario 'null': every arm .15.
usage: u7_synth.py ITEMS_U7.json SCENARIO OUT_DIR"""
import json
import random
import sys
from pathlib import Path

items, scen, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
it = json.load(open(items, encoding="utf-8"))
rng = random.Random(7)
HIT = {"redundancy": {"base": .05, "a": .15, "b": .45, "c": .15, "d": .20}, "null": {"base": .05, "a": .15, "b": .15, "c": .15, "d": .15}}[scen]
pi = {}
for p in it["pairs"]:
    pi.setdefault(p["edited"], []).append((p, "e")); pi.setdefault(p["control"], []).append((p, "c"))
recs = []
for s in HIT:
    for cond in ("host", "kab", "ar"):
        for t in it["texts"]:
            tg = {}
            for p, kind in pi.get(t["text_id"], []):
                ph = HIT[s] + (.25 if cond == "kab" and s != "base" else 0)
                v = (1.0 if rng.random() < ph else -1.0) if kind == "e" else (1.0 if rng.random() < .03 else -1.0)
                tg[str(p["phone_index"])] = {"status": "ok", "scores": {p["contrast"]: v}}
            recs.append({"system": f"{s}+table", "condition": f"{s}@x" if cond == "host" else f"{s}@x~{cond}", "text_id": t["text_id"], "targets": tg})
json.dump({"records": recs}, open(out / "panel_scores.json", "w"), ensure_ascii=False)
with open(out / "inlang_tokens.jsonl", "w", encoding="utf-8") as f:
    for s in HIT:
        hit = .1 if s == "base" else .7
        for role in ("kab_q", "ar_q"):
            for i in range(120):
                for mem, rate in (("marked", hit), ("plain", .05)):
                    f.write(json.dumps({"model": s, "role": role, "item": f"{role}{i}", "seed": 11, "pair": "q|k", "phone": "q" if mem == "marked" else "k",
                                        "member": mem, "position": "medial", "score": 0, "judged_marked": rng.random() < rate}, ensure_ascii=False) + "\n")
print("SYNTH_DONE", scen, len(recs))
