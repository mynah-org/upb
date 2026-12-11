#!/usr/bin/env python3
"""Plain-twin panel: evaluation rows that hold the PLAIN member of a pair and none of the excluded (marked) segments,
with an explicit independent prompt chosen by the same rule as the held-out panel (acq/xz/build_xz_panel2.build),
so that false alarms are read on enough tokens (the held-out panel holds 24 plain z). Each row is tagged with the
strata that could explain a false alarm: another emphatic in the same WORD as a plain token (emphasis spread), in
the sentence, or in the prompt text. Nothing is selected by a model output.
usage: build_twin_panel.py KAB_EVAL.jsonl PLAIN EXCLUDE[,EXCLUDE...] OUT.jsonl [MAX_ROWS]   (refuses to overwrite)"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "acq", "xz"))
from build_xz_panel2 import build  # noqa: E402

EMPHASIS = "ˤ"


def build_twin(rows: list[dict], plain: str, exclude: list[str], max_rows: int = 0) -> tuple[list[dict], dict]:
    if plain in exclude or not all(exclude):
        raise ValueError("the plain member cannot be excluded")
    sel, info = build(rows, plain)
    out = []
    for r in sel:
        ipa = str(r["ipa"])
        if any(x in ipa for x in exclude):
            continue                                                         # holds a marked segment (the marked member contains the plain symbol)
        words = ipa.split()
        tok = sum(w.count(plain) for w in words)
        if not tok:
            continue
        out.append({**r, "twin_tokens": tok,
                    "emphatic_in_token_word": any(plain in w and EMPHASIS in w for w in words),
                    "emphatic_in_sentence": EMPHASIS in ipa, "emphatic_in_prompt": EMPHASIS in str(r["prompt_ipa"])})
    if max_rows and len(out) > max_rows:                                     # a fixed, model-independent subset: lowest digests
        out = sorted(out, key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())[:max_rows]
        order = {r["filename"]: i for i, r in enumerate(sel)}
        out.sort(key=lambda r: order[r["filename"]])
    stats = {"plain": plain, "excluded": exclude, "rows": len(out), "plain_tokens": sum(r["twin_tokens"] for r in out),
             "speakers": len({r["speaker"] for r in out}), "rows_emphatic_in_token_word": sum(r["emphatic_in_token_word"] for r in out),
             "rows_emphatic_in_sentence": sum(r["emphatic_in_sentence"] for r in out), "rows_emphatic_in_prompt": sum(r["emphatic_in_prompt"] for r in out),
             "left_out_no_independent_prompt": info["left_out_no_independent_prompt"], "prompt_rule": info["prompt_rule"]}
    return out, stats


def main(argv: list[str]) -> int:
    src, plain, exclude, out = argv[0], argv[1], [x for x in argv[2].split(",") if x], argv[3]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr)
        return 6
    rows = [json.loads(x) for x in open(src, encoding="utf-8") if x.strip()]
    sel, stats = build_twin(rows, plain, exclude, int(argv[4]) if len(argv) > 4 else 0)
    if not sel:
        print("no row", file=sys.stderr)
        return 4
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sel)
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        f.write(body); f.flush(); os.fsync(f.fileno())
    os.replace(out + ".tmp", out)
    stats.update({"source": src, "source_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(), "sha256": hashlib.sha256(body.encode()).hexdigest()})
    json.dump(stats, open(out + ".info.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
