#!/usr/bin/env python3
"""Manifest of the matched text x prompt x seed stopping experiment (EOS investigation, 2026-12-09).

Items are taken from a finished seed-variance run (`R9b-EOSSEED-*`, eight noise streams): H = capped in at least six
streams, M = capped in one or two, N = never capped. Every chosen item is used both as a TEXT and as a PROMPT donor
(full crossing), so "the failure follows the text" and "the failure follows the prompt" are read on the same items.
Controls on every text: independent same-language prompts (never-capping items outside the crossed set) and stable
cross-language prompts (items of another language that never capped).

A crossed row keeps the text item's target recording as reference and takes the donor's prompt recording; the own
cell keeps the panel row unchanged (prompt = leading split of the same recording). Selection is deterministic
(sorted by file name). Nothing is generated here.

usage: build_factorial.py SEEDRUN_DIR PANEL.jsonl OUT_DIR [--lang yo] [--control-lang en] [--h 5] [--m 2] [--n 5]
       [--independent 2] [--cross 2]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def groups(records, lang):
    """file name -> number of capped streams, for one language (pure)."""
    caps = defaultdict(int)
    for r in records:
        if r["language"] == lang:
            caps[r["filename"]] += bool(r["hit_max_frames"])
    return dict(caps)


def pick(caps, n_h, n_m, n_n):
    """Deterministic choice per group; returns ({label: file name}, remaining never-capping names) (pure)."""
    h = sorted(f for f, c in caps.items() if c >= 6)
    m = sorted(f for f, c in caps.items() if 1 <= c <= 2)
    n = sorted(f for f, c in caps.items() if c == 0)
    chosen = {}
    for tag, names, k in (("H", h, n_h), ("M", m, n_m), ("N", n, n_n)):
        for i, f in enumerate(names[:k], 1):
            chosen[f"{tag}{i}"] = f
    return chosen, n[n_n:]


def rows(chosen, independent, cross, panel):
    """The crossed manifest rows (pure)."""
    out = []
    donors = [(lab, f, "crossed") for lab, f in chosen.items()]
    donors += [(f"I{i}", f, "independent_same_language") for i, f in enumerate(independent, 1)]
    donors += [(f"X{i}", f, "cross_language") for i, f in enumerate(cross, 1)]
    for tlab, tf in chosen.items():
        t = panel[tf]
        for plab, pf, kind in donors:
            p = panel[pf]
            base = {"filename": f"{tlab}__P{plab}", "text_label": tlab, "prompt_label": plab, "text_item": tf,
                    "prompt_item": pf, "text_group": tlab[0], "prompt_group": plab[0]}
            if tf == pf:
                out.append({**t, **base, "prompt_kind": "own"})
            else:
                row = {k: v for k, v in t.items() if k not in ("self_prompt", "split", "prompt_audio")}
                out.append({**row, **base, "prompt_kind": kind, "prompt_audio": p["prompt_audio"],
                            "prompt_speaker": p["speaker"], "prompt_language": p["language"]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seedrun", type=Path)
    ap.add_argument("panel", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--lang", default="yo")
    ap.add_argument("--control-lang", default="en")
    ap.add_argument("--h", type=int, default=5)
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--independent", type=int, default=2)
    ap.add_argument("--cross", type=int, default=2)
    a = ap.parse_args()
    records = json.loads((a.seedrun / "recognition_input.json").read_text())["records"]
    panel = {}
    for line in a.panel.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            panel[r["filename"]] = r
    caps = groups(records, a.lang)
    chosen, spare = pick(caps, a.h, a.m, a.n)
    independent = spare[:a.independent]
    cross = sorted(f for f, c in groups(records, a.control_lang).items() if c == 0)[:a.cross]
    if len(independent) < a.independent or len(cross) < a.cross or not any(k[0] == "H" for k in chosen):
        raise SystemExit(f"not enough items: chosen={sorted(chosen)} independent={len(independent)} cross={len(cross)}")
    out = rows(chosen, independent, cross, panel)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    design = {"source_run": str(a.seedrun), "language": a.lang, "control_language": a.control_lang,
              "texts": {lab: {"item": f, "capped_streams_in_source": caps[f]} for lab, f in chosen.items()},
              "independent_prompts": independent, "cross_language_prompts": cross, "rows": len(out)}
    (a.out / "design.json").write_text(json.dumps(design, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"rows": len(out), "texts": len(chosen), "prompts_per_text": len(out) // max(len(chosen), 1)}))


if __name__ == "__main__":
    main()
