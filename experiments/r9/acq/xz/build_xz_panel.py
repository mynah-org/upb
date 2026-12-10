#!/usr/bin/env python3
"""Held-out-segment panel for the composition stages: every row of the pre-registered Kabyle evaluation manifest
(speakers disjoint from the training rows) whose IPA holds the segment, in manifest order. Nothing is selected by
any model output. The standard readout takes 200 of the 1,352 rows and so sees 19 tokens of zˤ; this panel takes
all rows with the segment (zˤ: 146 rows, 151 tokens, 123 speakers).
usage: build_xz_panel.py KAB_EVAL.jsonl SEGMENT OUT.jsonl   (refuses to overwrite)"""
import hashlib
import json
import os
import sys


def select(rows: list[dict], segment: str) -> list[dict]:
    return [r for r in rows if segment in r["ipa"]]


def main(argv: list[str]) -> int:
    src, seg, out = argv[:3]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr)
        return 6
    rows = [json.loads(x) for x in open(src, encoding="utf-8") if x.strip()]
    sel = select(rows, seg)
    if not sel:
        print("no row holds the segment", file=sys.stderr)
        return 4
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sel)
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        f.write(body)
        f.flush(); os.fsync(f.fileno())
    os.replace(out + ".tmp", out)
    info = {"segment": seg, "source": src, "source_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(), "rows": len(sel),
            "tokens": sum(r["ipa"].count(seg) for r in sel), "speakers": len({r["speaker"] for r in sel}), "sha256": hashlib.sha256(body.encode()).hexdigest()}
    json.dump(info, open(out + ".info.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
