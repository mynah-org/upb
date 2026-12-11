#!/usr/bin/env python3
"""Replacement held-out-segment panel (declared 2026-12-11; the first panel, build_xz_panel.py, stays as it is).

Why: the first panel was given to the evaluator as its whole manifest, and the evaluator takes a row's prompt from a
same-speaker row OF THE MANIFEST whose recording and text both differ. 100 of the 146 rows had no such row inside the
panel (123 speakers), so only 46 were generated and the runs failed their completeness check.

This panel holds the same target rows (every row of the pre-registered Kabyle evaluation manifest whose IPA holds the
segment, manifest order, nothing selected by a model output). Each row carries an explicit prompt taken from the
WHOLE evaluation manifest under the evaluator's own independence rule (same language and speaker, different
recording, different text; choice by the evaluator's digest rule over the candidates sorted by filename). The rule is
not relaxed: a row without such a recording is left out and counted. One restriction is added: candidates whose text
holds the segment are used only when the speaker has no other candidate, and such rows are marked
(`prompt_holds_segment`), because a prompt in which the speaker utters the held-out segment could carry it
acoustically. The readout can therefore be stratified.
usage: build_xz_panel2.py KAB_EVAL.jsonl SEGMENT OUT.jsonl   (refuses to overwrite)"""
import hashlib
import json
import os
import sys
from collections import defaultdict


def build(rows: list[dict], segment: str) -> tuple[list[dict], dict]:
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[(str(r["language"]), str(r["speaker"]))].append(r)
    out, left_out = [], []
    for r in rows:
        if segment not in r["ipa"]:
            continue
        audio = os.path.realpath(str(r["audio"]))
        mates = sorted((m for m in by_spk[(str(r["language"]), str(r["speaker"]))]
                        if os.path.realpath(str(m["audio"])) != audio and str(m["ipa"]).strip() != str(r["ipa"]).strip()),
                       key=lambda m: m["filename"])
        free = [m for m in mates if segment not in m["ipa"]]
        pool = free or mates
        if not pool:
            left_out.append(r["filename"])
            continue
        m = pool[int(hashlib.sha256(str(r["filename"]).encode()).hexdigest(), 16) % len(pool)]
        out.append({**r, "prompt_audio": str(m["audio"]), "prompt_ipa": str(m["ipa"]), "prompt_filename": str(m["filename"]),
                    "prompt_holds_segment": not free})
    info = {"segment": segment, "rows_with_segment": len(out) + len(left_out), "rows": len(out), "left_out_no_independent_prompt": left_out,
            "rows_prompt_holds_segment": sum(r["prompt_holds_segment"] for r in out), "tokens": sum(r["ipa"].count(segment) for r in out),
            "speakers": len({r["speaker"] for r in out}), "prompt_rule": "same language and speaker, different recording, different text, from the whole evaluation manifest"}
    return out, info


def main(argv: list[str]) -> int:
    src, seg, out = argv[:3]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr)
        return 6
    rows = [json.loads(x) for x in open(src, encoding="utf-8") if x.strip()]
    sel, info = build(rows, seg)
    if not sel:
        print("no row holds the segment with an independent prompt", file=sys.stderr)
        return 4
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sel)
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        f.write(body)
        f.flush(); os.fsync(f.fileno())
    os.replace(out + ".tmp", out)
    info.update({"source": src, "source_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(), "sha256": hashlib.sha256(body.encode()).hexdigest()})
    json.dump(info, open(out + ".info.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
