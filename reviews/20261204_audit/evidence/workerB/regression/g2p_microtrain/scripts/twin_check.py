#!/usr/bin/env python3
"""Are two training manifests twins that differ ONLY in the labels of the changed languages? (CPU, read-only, streams.)

    twin_check.py OLD.jsonl NEW.jsonl --langs zu,xh,sn,yo,ha,lg,rw,sw,am --out REPORT.json

Line by line (same order required): every row of another language must be identical (all fields); a row of a changed
language may differ only in `transcript`, `words[].word` (same count, same timestamps) and the bookkeeping fields the
relabel adds (`transcript_prev`, `g2p`); `transcript_prev` must equal OLD's transcript. Consistency of NEW: the words'
text joined by spaces must equal the transcript (the trainer's prompt cut reads `words[].word`, the uncut path reads
`transcript`); a row whose transcript changed but whose words did not is counted (`words_stale`). Exit 0 = twins, 1 =
not twins (report says why).
"""
import argparse
import collections
import json
import sys

ALLOWED = {"transcript", "words", "transcript_prev", "g2p"}


def lang_of(path: str) -> str:
    parts = path.split("/data/")
    return parts[1].split("/")[0].split(".")[0] if len(parts) > 1 else "?"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("old"); ap.add_argument("new")
    ap.add_argument("--langs", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    langs = set(a.langs.split(","))
    st = collections.defaultdict(collections.Counter)
    bad, n = [], 0
    with open(a.old, encoding="utf-8") as fo, open(a.new, encoding="utf-8") as fn:
        while True:
            lo, ln = fo.readline(), fn.readline()
            if not lo and not ln:
                break
            if not lo or not ln:
                bad.append({"line": n, "why": "line counts differ"}); break
            n += 1
            o, w = json.loads(lo), json.loads(ln)
            L = lang_of(o.get("path", ""))
            s = st[L]
            s["rows"] += 1
            if o.get("path") != w.get("path"):
                bad.append({"line": n, "why": "path differs"}); break
            if L not in langs:
                if o != w:
                    s["foreign_row_changed"] += 1
                    if len(bad) < 20:
                        bad.append({"line": n, "lang": L, "why": "row of an unchanged language differs",
                                    "keys": sorted(k for k in set(o) | set(w) if o.get(k) != w.get(k))})
                continue
            extra = sorted(k for k in set(o) | set(w) if o.get(k) != w.get(k) and k not in ALLOWED)
            if extra:
                s["other_field_changed"] += 1
                if len(bad) < 20:
                    bad.append({"line": n, "lang": L, "why": "field outside the labels changed", "keys": extra})
            if "transcript_prev" in w and w["transcript_prev"] != o.get("transcript"):
                s["transcript_prev_mismatch"] += 1
            ow, nw = o.get("words") or [], w.get("words") or []
            if len(ow) != len(nw) or any((x.get("start"), x.get("end")) != (y.get("start"), y.get("end"))
                                         for x, y in zip(ow, nw)):
                s["word_times_changed"] += 1
            changed = o.get("transcript") != w.get("transcript")
            s["transcript_changed"] += changed
            if ow and " ".join(x["word"] for x in ow) != o.get("transcript"):
                s["old_words_text_inconsistent"] += 1           # the original manifest's own state, for reference
            if nw and " ".join(x["word"] for x in nw) != w.get("transcript"):
                s["words_text_inconsistent"] += 1
                if changed and [x["word"] for x in nw] == [x["word"] for x in ow]:
                    s["words_stale"] += 1
                    if s["words_stale"] <= 3:
                        bad.append({"line": n, "lang": L, "why": "transcript relabelled, words[].word not",
                                    "old": o.get("transcript", "")[:120], "new": w.get("transcript", "")[:120]})
    hard = {k for c in st.values() for k in ("foreign_row_changed", "other_field_changed", "transcript_prev_mismatch",
                                               "word_times_changed") if c[k]}
    report = {"old": a.old, "new": a.new, "lines": n, "changed_langs": sorted(langs),
              "by_lang": {k: dict(v) for k, v in sorted(st.items())}, "examples": bad,
              "hard_failures": sorted(hard), "line_count_or_path_failure": any(b["why"] in ("line counts differ",
                                                                                          "path differs") for b in bad)}
    stale = {k: c["words_stale"] for k, c in st.items() if c["words_stale"]}
    incons = {k: c["words_text_inconsistent"] for k, c in st.items() if c["words_text_inconsistent"]}
    report["verdict"] = ("FAIL" if hard or report["line_count_or_path_failure"] else
                         "WARNING" if stale or incons else "PASS")
    json.dump(report, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("TWIN lines", n, "verdict", report["verdict"], "hard", sorted(hard), "words_stale", stale,
          "words_text_inconsistent", incons, flush=True)
    for L in sorted(langs):
        c = st[L]
        print("TWIN", L, "rows", c["rows"], "transcript_changed", c["transcript_changed"], flush=True)
    return 0 if report["verdict"] != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
