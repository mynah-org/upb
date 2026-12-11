#!/usr/bin/env python3
"""Segment inventory of one or more manifests: {stress-free segment key: tokens}, by the encoder's own segmentation
(pure Python; needs the repository's `upbn` on the path). usage: inventory.py OUT.json MANIFEST.jsonl [...] [--language kab]"""
import json
import os
import sys


def main(argv):
    lang = None
    if "--language" in argv:
        i = argv.index("--language"); lang = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    out, manifests = argv[0], argv[1:]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    from upbn import phonetics_v2 as v2
    cfg = v2.SegmenterConfig(stress="attach", feature_version=2)
    inv: dict = {}
    for m in manifests:
        for line in open(m, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if lang and str(r.get("language")) != lang:
                continue
            for t in v2.segment_utterance(r["ipa"], cfg):
                k = v2.base_segment_key(t.text)
                inv[k] = inv.get(k, 0) + 1
    json.dump(dict(sorted(inv.items())), open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"types": len(inv), "tokens": sum(inv.values())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
