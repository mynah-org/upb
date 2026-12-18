#!/usr/bin/env python3
"""Build calibration panels and generation-eval panels (pure JSONL, no audio).

make_panels.py panel PANEL_OUT POOL.jsonl [POOL.jsonl ...] [--max-per-speaker N]
  Dedupe rows by filename (first occurrence wins), sort deterministically by
  sha256(filename) (the nasal-panel order), optionally cap utterances per speaker.
  Refuses to overwrite PANEL_OUT.

make_panels.py gen EVAL_MANIFEST.jsonl WAV_DIR PANEL_OUT
  Join generated wav files (upb_true_cfg2__<lang>__<rest>__s<seed>.wav) to eval-manifest
  rows (filename "<lang>__<rest>") and write exporter panel rows whose `audio` points at
  the wav and whose `ipa`/`language`/`speaker` come from the eval row. Prints a JSON
  summary (matched / wav-without-row / row-without-wav). Refuses to overwrite.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path


def dedupe_sort_hash(rows, max_per_speaker=0):
    seen, uniq = set(), []
    for r in rows:
        fn = str(r.get("filename", ""))
        if fn in seen:
            continue
        seen.add(fn)
        uniq.append(r)
    uniq.sort(key=lambda r: hashlib.sha256(str(r.get("filename", "")).encode()).hexdigest())
    if max_per_speaker:
        kept, per = [], collections.Counter()
        for r in uniq:
            sp = str(r.get("speaker", ""))
            if per[sp] >= max_per_speaker:
                continue
            per[sp] += 1
            kept.append(r)
        return kept
    return uniq


def cmd_panel(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("pools", nargs="+")
    ap.add_argument("--max-per-speaker", type=int, default=0)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    rows = []
    for p in a.pools:
        rows += [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
    kept = dedupe_sort_hash(rows, a.max_per_speaker)
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in kept:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"in_rows": len(rows), "panel_rows": len(kept),
                     "speakers": len({str(r.get("speaker")) for r in kept})}))
    return 0


WAV_RE = re.compile(r"^upb_true_cfg2__([a-z]+)__(.+)__s\d+\.wav$")


def gen_rows(eval_rows, wav_paths):
    """Pure join: -> (panel_rows, summary). wav_paths: list[Path]."""
    by_fn = {str(r.get("filename", "")): r for r in eval_rows}
    out, unmatched_wav, matched_fn = [], [], set()
    for w in sorted(wav_paths):
        m = WAV_RE.match(w.name)
        if not m:
            unmatched_wav.append(w.name)
            continue
        fn = f"{m.group(1)}__{m.group(2)}"
        row = by_fn.get(fn)
        if row is None:
            unmatched_wav.append(w.name)
            continue
        matched_fn.add(fn)
        out.append({"filename": fn, "audio": str(w), "ipa": row.get("ipa", ""),
                    "language": row.get("language", ""), "speaker": str(row.get("speaker", ""))})
    summary = {"wav_total": len(wav_paths), "matched": len(out),
               "wav_without_eval_row": unmatched_wav,
               "eval_rows_without_wav": sorted(set(by_fn) - matched_fn)}
    return out, summary


def cmd_gen(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_manifest")
    ap.add_argument("wav_dir", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    eval_rows = [json.loads(x) for x in open(a.eval_manifest, encoding="utf-8") if x.strip()]
    rows, summary = gen_rows(eval_rows, sorted(a.wav_dir.glob("*.wav")))
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if rows and not summary["wav_without_eval_row"] else 4


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("panel", "gen"):
        print(__doc__, file=sys.stderr)
        return 2
    # subcommand is argv[0]; the two CLIs above are panel/gen via wrapper below
    return {"panel": cmd_panel, "gen": cmd_gen}[argv[0]](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
