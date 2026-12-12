#!/usr/bin/env python3
"""Joint reading of probed contrasts: modifier / contrast marking AND the decoded consonant, with the twin's false
alarms and the confusion rows (pure reading of identity_extract.py outputs; EXPLORATORY decode, see identity_summary.py).

usage: joint_table.py OUT.json CONTRAST[,CONTRAST...] NAME=FILE[+FILE...] [...] [--only-files LIST.txt]
  CONTRAST  target|twin[|identity]   e.g. zˤ|z (identity = the twin: an emphatic is decoded as its base), q|k|q,
            ħ|h|ħ (identity = the symbol the recogniser should give for the target).
  --only-files  keep the tokens whose `filename` is listed (to read an existing export on a sub-panel).
Per system and contrast: target tokens read, judged marked (probe score > 0), decoded as the identity symbol, both;
the twin's tokens scored and judged marked (false alarms) and decoded as the twin; the decode counts of both."""
import json
import os
import sys
from collections import Counter


def dec(r):
    return "deleted" if r.get("decode_op") == "del" else str(r.get("decode_symbol"))


def read(rows, target, twin, ident):
    pair = f"{target}|{twin}"
    sym = lambda r: str(r.get("sym", "")).replace("ː", "")  # noqa: E731
    t = [r for r in rows if sym(r) == target and r.get("decode_op") is not None]
    w = [r for r in rows if sym(r) == twin and r.get("decode_op") is not None]
    ts = [r for r in t if (r.get("scores") or {}).get(pair) is not None]
    ws = [r for r in w if (r.get("scores") or {}).get(pair) is not None]
    marked = [r for r in ts if r["scores"][pair] > 0]
    return {"target_read": len(t), "target_scored": len(ts), "marked": len(marked), "decoded_identity": sum(dec(r) == ident for r in t),
            "marked_and_identity": sum(dec(r) == ident for r in marked), "target_decodes": dict(Counter(dec(r) for r in t).most_common(8)),
            "twin_read": len(w), "twin_scored": len(ws), "twin_marked": sum(r["scores"][pair] > 0 for r in ws), "twin_decoded_twin": sum(dec(r) == twin for r in w),
            "twin_decodes": dict(Counter(dec(r) for r in w).most_common(8))}


def main(argv):
    only = None
    if "--only-files" in argv:
        i = argv.index("--only-files"); only = {x.strip() for x in open(argv[i + 1], encoding="utf-8") if x.strip()}; argv = argv[:i] + argv[i + 2:]
    if len(argv) < 3:
        print(__doc__, file=sys.stderr); return 2
    out, contrasts = argv[0], [c.split("|") for c in argv[1].split(",")]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    res = {"schema": "upb-joint-table/1", "reading": "EXPLORATORY decode; probe = judged marked at the expected position", "only_files": None if only is None else len(only), "systems": {}}
    for spec in argv[2:]:
        name, files = spec.split("=", 1)
        rows = [json.loads(x) for f in files.split("+") for x in open(f, encoding="utf-8") if x.strip()]
        if only is not None:
            rows = [r for r in rows if str(r.get("filename")) in only]
        res["systems"][name] = {}
        for c in contrasts:
            target, twin, ident = c[0], c[1], (c[2] if len(c) > 2 else c[1])
            r = res["systems"][name]["|".join(c)] = read(rows, target, twin, ident)
            print(f"{name:22} {target}|{twin}: n {r['target_read']:4} marked {r['marked']:4} id({ident}) {r['decoded_identity']:4} both {r['marked_and_identity']:4} | twin FA {r['twin_marked']}/{r['twin_scored']} twin ok {r['twin_decoded_twin']}/{r['twin_read']} | {r['target_decodes']}")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
