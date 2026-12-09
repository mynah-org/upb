#!/usr/bin/env python3
"""IPA of the evaluation texts for the NEW arm, made by exactly the labelling path of its training manifest
(label_words.analyse with the v2 tables of the code snapshot; same numeral expander and outcome rules) (CPU).

    eval_ipa_map.py --code CODE_SNAPSHOT --texts texts_af.json [--texts ...] --langs zu,... --out IPA_MAP.json

Writes {lang: {text: ipa}} for the items whose every word is usable, and EVAL_EXCLUDED (items with a word routed out
or invalid): scoring removes those items from EVERY arm. Also checks that the serving frontend of the snapshot
(PhonemeFrontend, g2p_tables v2) gives the same IPA for every mapped item (serving parity at evaluation).
"""
import argparse, json, re, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True); ap.add_argument("--texts", action="append", required=True)
ap.add_argument("--langs", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
code = Path(a.code); sys.path.insert(0, str(code)); sys.path.insert(0, str(code / "labs" / "phoneme_tts"))
import ipa_words as IW, label_words as LW
from hybrid.text import rbnf
from hybrid.tts.phonemes import frontend as PF
langs = set(a.langs.split(","))


def expander(lang):
    p = code / "hybrid" / "text" / "data" / "numbers" / f"{lang}.json"
    if not p.exists() or json.loads(p.read_text()).get("source") != "cldr":
        return None
    return lambda tok, L: rbnf.spell(int(tok), L) if re.fullmatch(r"\d{1,9}", tok) else None


be = {L: IW.RuleG2P(L, version="v2") for L in langs}
front = PF.PhonemeFrontend({L: "rules" for L in langs}, g2p_tables="v2")
m, excl, parity_bad, n = {}, [], [], 0
for t in a.texts:
    for x in json.loads(Path(t).read_text()):
        L = x["lang"]
        if L not in langs:
            continue
        n += 1
        labels = LW.analyse(x["text"], L, be[L], expand=expander(L))
        if not LW.usable(labels):
            excl.append({"lang": L, "i": x["i"], "text": x["text"],
                         "words": [(w.orth, w.status, w.problems) for w in labels if w.status not in LW.USABLE]})
            continue
        ipa = " ".join(w.ipa for w in labels)
        m.setdefault(L, {})[x["text"]] = ipa
        if not any(w.status == "expanded" for w in labels) and front.ipa(x["text"], L) != ipa:
            parity_bad.append({"lang": L, "i": x["i"], "map": ipa, "frontend": front.ipa(x["text"], L)})
json.dump(m, open(a.out, "x"), ensure_ascii=False, indent=1)
json.dump({"excluded": excl, "parity_mismatch": parity_bad, "items": n}, open(a.out.replace(".json", "_EXCLUDED.json"), "x"),
          ensure_ascii=False, indent=1)
print("EVAL_IPA_MAP items", n, "mapped", sum(len(v) for v in m.values()), "excluded", len(excl),
      "serving_parity_mismatch", len(parity_bad), flush=True)
sys.exit(1 if parity_bad else 0)
