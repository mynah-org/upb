#!/usr/bin/env python3
"""Build the CV17 held-out subset manifest carrying U6 tokens for the 4 tasked pairs (pure stdlib).

Subset definition (paired-comparison denominator): distinct CV items (item startswith
common_voice_ar_) appearing in u6/prereg/tokens.jsonl with pair in {q|k, ħ|h, ʕ|ħ, sˤ|s}.
These are exactly the items contributing tokens to the Real->Real primary cells in
reviews/20261219_arprobe/REPORT.md §3. Items whose IPA contains a probed phone but which
contributed zero scored tokens on real audio are excluded by design: they would add
codec-only tokens with no real counterpart and break the paired drop comparison.
Rows are taken verbatim from u6/prereg_set.jsonl (cv17-test only), order preserved.

usage: build_subset.py OUT_MANIFEST.jsonl OUT_INVENTORY.json [--selftest]
Refuses to overwrite either output.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path

HOME = Path.home()
U6 = HOME / "fable-upb-staging/regression/ar_donor/u6"
PAIRS = ["q|k", "ħ|h", "ʕ|ħ", "sˤ|s"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def selftest() -> int:
    # pure-logic sanity on synthetic rows (no filesystem inputs)
    rows = [
        {"pair": "q|k", "item": "common_voice_ar_1", "source": "cv17"},
        {"pair": "ħ|h", "item": "common_voice_ar_1", "source": "cv17"},
        {"pair": "q|k", "item": "common_voice_ar_2", "source": "cv17"},
        {"pair": "tˤ|t", "item": "common_voice_ar_3", "source": "cv17"},
        {"pair": "q|k", "item": "fleurs_xyz", "source": "fleurs"},
    ]
    items = {r["item"] for r in rows if r["pair"] in PAIRS and r["item"].startswith("common_voice_ar_")}
    assert items == {"common_voice_ar_1", "common_voice_ar_2"}, items
    print("SELFTEST PASS")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_manifest", type=Path, nargs="?")
    ap.add_argument("out_inventory", type=Path, nargs="?")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.out_manifest is None or a.out_inventory is None:
        ap.error("OUT_MANIFEST OUT_INVENTORY required (or --selftest)")
    for p in (a.out_manifest, a.out_inventory):
        if p.exists():
            print(f"{p} exists: refusing to overwrite", file=sys.stderr)
            return 6
    tok_path = U6 / "prereg/tokens.jsonl"
    set_path = U6 / "prereg_set.jsonl"
    rows = [json.loads(l) for l in open(tok_path, encoding="utf-8") if l.strip()]
    cv = [r for r in rows if r["item"].startswith("common_voice_ar_") and r["pair"] in PAIRS]
    per_pair_items = {p: sorted({r["item"] for r in cv if r["pair"] == p}) for p in PAIRS}
    per_pair_tokens = dict(collections.Counter(r["pair"] for r in cv))
    subset_items = sorted({r["item"] for r in cv})
    subset_set = set(subset_items)
    prows = [json.loads(l) for l in open(set_path, encoding="utf-8") if l.strip()]
    cv_set = [r for r in prows if str(r.get("source")) == "cv17-test"]
    by_name = {}
    for r in cv_set:
        assert r["filename"] not in by_name, f"duplicate cv filename {r['filename']}"
        by_name[r["filename"]] = r
    missing = subset_set - set(by_name)
    if missing:
        print(f"subset items absent from prereg_set cv rows: {sorted(missing)[:5]} ...", file=sys.stderr)
        return 5
    kept = [r for r in cv_set if r["filename"] in subset_set]  # prereg order preserved
    assert [r["filename"] for r in kept] and {r["filename"] for r in kept} == subset_set
    missing_audio = [r["filename"] for r in kept if not os.path.exists(str(r.get("audio", "")))]
    # codec_ceiling row_skip_reason pre-check (audio/speaker/ipa-or-language), mirrored here
    skip = []
    for i, r in enumerate(kept):
        if not str(r.get("audio") or "").strip():
            skip.append((i, "missing audio"))
        elif not str(r.get("speaker") or "").strip() or str(r["speaker"]).strip() == "None":
            skip.append((i, "missing speaker"))
        elif not str(r.get("ipa") or "").strip() and not str(r.get("language") or "").strip():
            skip.append((i, "missing ipa and language"))
    a.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_manifest, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    inv = {
        "schema": "arcodec-subset/1",
        "tokens_path": str(tok_path), "tokens_sha256": sha256_file(tok_path),
        "prereg_set_path": str(set_path), "prereg_set_sha256": sha256_file(set_path),
        "pairs": PAIRS,
        "cv_prereg_rows": len(cv_set),
        "cv_prereg_speakers": len({r.get("speaker") for r in cv_set}),
        "per_pair_cv_tokens": per_pair_tokens,
        "per_pair_cv_items": {p: len(v) for p, v in per_pair_items.items()},
        "per_pair_cv_speakers": {p: len({r["speaker"] for r in cv if r["pair"] == p}) for p in PAIRS},
        "subset_items": len(subset_items),
        "subset_speakers": len({r.get("speaker") for r in kept}),
        "subset_tokens_total_4pairs": len(cv),
        "excluded_cv_items_no_4pair_token": len(cv_set) - len(subset_items),
        "missing_audio_in_subset": missing_audio,
        "codec_row_skip_reasons_in_subset": skip,
        "subset_manifest": str(a.out_manifest),
        "subset_manifest_sha256": sha256_file(a.out_manifest),
        "subset_manifest_rows": len(kept),
    }
    a.out_inventory.write_text(json.dumps(inv, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: inv[k] for k in ("cv_prereg_rows", "subset_items", "subset_speakers",
                                          "subset_tokens_total_4pairs", "per_pair_cv_items",
                                          "per_pair_cv_tokens", "excluded_cv_items_no_4pair_token")},
                     ensure_ascii=False, indent=1))
    print("BUILD_SUBSET_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
