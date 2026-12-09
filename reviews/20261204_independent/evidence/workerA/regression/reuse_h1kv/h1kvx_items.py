"""H1KV-x items (CPU, stdlib): extend the H1 2x2 sub-sample to every usable calibrated q|k / zˤ|z pair.
Existing 40 sub2x2 pairs keep their Kabyle voice; new pairs get voices continuing the same speaker cycle (hash order of
h1_build.py), except that a control text already assigned a voice keeps it (fixes the shared-control conflict).
New pairs are flagged x_new. usage: h1kvx_items.py ITEMS.json REALCAL.json OUT.json"""
import json, sys, hashlib
items, realcal, out = sys.argv[1:4]
it = json.load(open(items, encoding="utf-8"))
rc = json.load(open(realcal, encoding="utf-8"))["cells"]
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
old = [p for p in it["pairs"] if p.get("sub2x2")]
# speaker cycle as used by h1_build (recover order from the old assignment, first occurrence)
cycle = []
for p in old:
    if p["kab_voice"] not in cycle:
        cycle.append(p["kab_voice"])
text_voice = {}
for p in old:
    text_voice.setdefault(p["edited"], p["kab_voice"]); text_voice.setdefault(p["control"], p["kab_voice"])
new = []
for key in ("q|k", "zˤ|z"):
    cs = sorted([p for p in it["pairs"] if p["pool"] == "cal" and p["contrast"] == key and not p.get("sub2x2")
                 and rc.get(f"{p['language']}|{key}|medial", {}).get("usable")], key=lambda p: h("2x2|" + p["pair_id"]))
    new += cs
i = len(old)
for p in new:
    v = text_voice.get(p["control"]) or text_voice.get(p["edited"])
    if v is None:
        v = cycle[i % len(cycle)]; i += 1
    p["sub2x2"] = True; p["x_new"] = True; p["kab_voice"] = v
    text_voice.setdefault(p["edited"], v); text_voice.setdefault(p["control"], v)
it["h1kvx"] = {"n_old": len(old), "n_new": len(new), "n_voices": len(cycle), "note": "x_new pairs added for H1KV-x"}
json.dump(it, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print(json.dumps(it["h1kvx"]), "texts_new", len({t for p in new for t in (p["edited"], p["control"])}))
