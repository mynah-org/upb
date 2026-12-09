"""Load a pack and transcribe words with the clean-room engine (pure python)."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
import rule_g2p  # noqa: E402

def load(lang: str):
    d = ROOT / "packs" / lang
    rules = rule_g2p.load_map((d / f"{lang}.csv").read_text(encoding="utf-8"))
    rw = d / f"{lang}.rewrites.json"
    pre = d / f"{lang}.pre.json"
    return (rules, json.loads(rw.read_text()) if rw.exists() else None,
            rule_g2p.load_pre(pre.read_text(encoding="utf-8")) if pre.exists() else None)

def g2p(lang: str, word: str, _cache={}) -> str:
    if lang not in _cache:
        _cache[lang] = load(lang)
    rules, rw, pre = _cache[lang]
    return rule_g2p.apply_rules(word, rules, rw, pre)

if __name__ == "__main__":
    for w in sys.argv[2:]:
        print(w, g2p(sys.argv[1], w))
