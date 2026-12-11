#!/usr/bin/env python3
"""What the phone recogniser decodes at the position of a probed segment, per system (pure reading of the files
written by identity_extract.py). EXPLORATORY: the recogniser has no pharyngealised symbols, so it can say whether the
consonant at the position is decoded as the expected BASE (z for zˤ) or as another one (s, ð, …) or is deleted; it is
not the calibrated identity rule of identity.py (no threshold, no copy-synthesis condition) and must be read against
the same count on REAL recordings, which is the ceiling of this reading.

Per system and segment: tokens, tokens with a reading, share decoded as the base, the other decoded symbols, and
the cross table with the modifier probe (judged marked x decoded as the base).
usage: identity_summary.py OUT.json SEGMENT BASE NAME=EXTRACTION.jsonl [...]      e.g.  zˤ z real=... hybrid=..."""
import json
import os
import sys
from collections import Counter


def summarise(rows: list[dict], segment: str, base: str, pair: str) -> dict:
    toks = [r for r in rows if str(r.get("sym", "")).replace("ː", "") == segment]
    read = [r for r in toks if r.get("decode_op") is not None]
    as_base = [r for r in read if r["decode_op"] in ("match", "sub") and r.get("decode_symbol") == base]
    other = Counter("deleted" if r["decode_op"] == "del" else str(r.get("decode_symbol")) for r in read if r not in as_base)
    cross = Counter()
    for r in read:
        s = (r.get("scores") or {}).get(pair)
        if s is None:
            cross["probe_unscored"] += 1
            continue
        cross[("marked" if s > 0 else "plain") + "_" + ("base" if r in as_base else "other")] += 1
    n = len(read)
    return {"tokens": len(toks), "read": n, "decoded_as_base": len(as_base), "share_decoded_as_base": None if not n else round(len(as_base) / n, 4),
            "other_decodings": dict(other.most_common(8)), "probe_by_decoding": dict(cross),
            "marked_and_base_over_all_tokens": None if not toks else round(cross["marked_base"] / len(toks), 4)}


def main(argv):
    if len(argv) < 4:
        print(__doc__, file=sys.stderr); return 2
    out, segment, base = argv[:3]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    pair = f"{segment}|{base}"
    res = {"schema": "upb-identity-summary/1", "segment": segment, "base": base, "reading": "EXPLORATORY: recogniser decode at the position; ceiling = the row of real recordings", "systems": {}}
    for spec in argv[3:]:
        name, path = spec.split("=", 1)
        rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
        res["systems"][name] = {"marked_segment": summarise(rows, segment, base, pair), "plain_twin": summarise(rows, base, base, pair)}
        m = res["systems"][name]["marked_segment"]
        print(f"{name:28} {segment}: read {m['read']}/{m['tokens']} decoded as {base} {m['share_decoded_as_base']} other {m['other_decodings']} probe x decoding {m['probe_by_decoding']}")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
