"""Agreement of every MIT table, through the real pipeline (ipa_words.RuleG2P: rules + regex rewrites + clean), with
the Mixed23 training labels; stress marks ignored on both sides. CPU, measure only. usage: measure_pipe.py MANIFEST [LANG ...]"""
import json, sys, unicodedata, collections, re
from pathlib import Path
H = Path(__file__).parent; sys.path.insert(0, str(H))
import ipa_words as IW
src = Path(sys.argv[1]); only = set(sys.argv[2:])
langs = [p.stem for p in (H / "g2p").glob("*.csv") if not only or p.stem in only]
be = {L: IW.RuleG2P(L, tables=H / "g2p") for L in langs}
S = lambda s: "".join(c for c in unicodedata.normalize("NFC", s) if unicodedata.category(c)[0] != "P" and c not in "ˈˌ")
st = collections.defaultdict(collections.Counter); df = collections.defaultdict(collections.Counter); seen = set()
for line in open(src, encoding="utf-8"):
    r = json.loads(line); p = r["path"]
    if p in seen: continue
    seen.add(p); parts = p.split("/data/")
    L = parts[1].split("/")[0].split(".")[0] if len(parts) > 1 else "?"
    if L not in be or not r.get("transcript_orig"): continue
    ow, iw = IW.words_of(r["transcript_orig"], L), r["transcript"].split()
    if len(ow) != len(iw): st[L]["mismatch"] += 1; continue
    ours = IW.phonemize_words(be[L], ow, keep_stress=False)
    for o, t in zip(ours, iw):
        o, t = S(o), S(t); st[L]["words"] += 1; st[L]["same"] += o == t
        if o != t: df[L][(t, o)] += 1
for L in sorted(st):
    s = st[L]; print(L, "words", s["words"], "agreement", round(s["same"] / max(1, s["words"]), 4), "mismatch_rows", s["mismatch"], "top", df[L].most_common(10))
