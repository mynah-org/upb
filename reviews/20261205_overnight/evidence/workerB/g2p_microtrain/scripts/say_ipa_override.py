#!/usr/bin/env python3
"""Run e1_cells_say.py (the unchanged fleurs_eval `say`) with the IPA of the mapped languages taken from IPA_MAP.json
(eval_ipa_map.py: the NEW arm's labelling path) instead of ipa_words.to_ipa; every other language goes through the
normal path. A text of a mapped language that is not in the map is an error (never a silent fallback to v1 tables).

    say_ipa_override.py IPA_MAP.json E1_CELLS_SAY.py <e1_cells_say.py arguments, unchanged>
"""
import json, runpy, sys

m = json.load(open(sys.argv[1], encoding="utf-8"))
script = sys.argv[2]
import ipa_words  # noqa: E402  (the code snapshot on PYTHONPATH)
orig = ipa_words.to_ipa


def to_ipa(text, lang, *args, **kw):
    if lang in m:
        if text not in m[lang]:
            raise KeyError(f"say_ipa_override: no mapped IPA for {lang} item {text[:60]!r}")
        return m[lang][text]
    return orig(text, lang, *args, **kw)


ipa_words.to_ipa = to_ipa
print("SAY_IPA_OVERRIDE langs", sorted(m), "items", sum(len(v) for v in m.values()), flush=True)
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name="__main__")
