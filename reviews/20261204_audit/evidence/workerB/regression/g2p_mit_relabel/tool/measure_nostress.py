"""Word agreement of every MIT rule table with the Mixed23 training labels, per language (CPU, measure only)."""
import json, sys, unicodedata, collections
from pathlib import Path
H = Path(__file__).parent; sys.path.insert(0, str(H))
from rule_g2p import load_map, apply_rules
src = Path(sys.argv[1])
tabs = {p.stem: load_map(p.read_text(encoding="utf-8")) for p in (H / "g2p").glob("*.csv")}
rw = {"am": json.loads((H / "g2p/am.rewrites.json").read_text())} if (H / "g2p/am.rewrites.json").exists() else {}
P = lambda s: "".join(c for c in s if unicodedata.category(c)[0] != "P" and c not in "ˈˌ")
st = collections.defaultdict(collections.Counter); df = collections.defaultdict(collections.Counter); seen = set()
langs_seen = collections.Counter()
for line in open(src, encoding="utf-8"):
    r = json.loads(line); p = r["path"]
    if p in seen: continue
    seen.add(p)
    parts = p.split("/data/")
    L = parts[1].split("/")[0] if len(parts) > 1 else "?"
    L = L.split(".")[0]; langs_seen[L] += 1
    if L not in tabs or not r.get("transcript_orig"): continue
    ow, iw = r["transcript_orig"].split(), r["transcript"].split()
    if len(ow) != len(iw): st[L]["mismatch"] += 1; continue
    for a, b in zip(ow, iw):
        o = P(apply_rules(a, tabs[L], rw.get(L))); t = P(unicodedata.normalize("NFC", b))
        st[L]["words"] += 1; st[L]["same"] += o == t
        if o != t: df[L][(t, o)] += 1
print("languages in manifest (unique utterances):", dict(langs_seen))
print("tables:", sorted(tabs))
for L in sorted(st):
    s = st[L]; print(L, "words", s["words"], "agreement", round(s["same"] / max(1, s["words"]), 4), "mismatch_rows", s["mismatch"], "top", df[L].most_common(6))
