#!/usr/bin/env python3
"""Filter ar v2 manifests to the written-vowels primary tier (CPU-only, stdlib+stats only).

Tier definitions mirror reviews/20261219_arprep/arprep_recount.py exactly
(arflr/arflr2 definitions):
  primary_by_field : vowels == "written"
  primary_by_count : n_vowel_guess == 0
  primary_by_flags : no "vowel_guess" and no "mater_guess" in flattened ipa_flags
  primary          : all three conjuncts
The arprep recount found the three conjuncts coincide on every row of all
eight v1/v2 manifests (mismatches 0). This filter keeps rows with
vowels=="written" and FAILS CLOSED if any row's field verdict disagrees
with the count/flags verdicts, or if any source audio of a kept row is
missing.

Inputs (dgx):
  ~/disk/ft-audio/ar_donor_20261204/manifests_g2p_v2/ar_train_full.jsonl
  ~/disk/ft-audio/ar_donor_20261204/manifests_g2p_v2/ar_heldout_all.jsonl
Outputs (written here under staging-step4/ar_donor/): one filtered JSONL per
input (original row order, original JSON objects re-dumped with
json.dumps(..., ensure_ascii=False) + trailing newline) and a deterministic
receipt (no timestamps; output files recorded by basename).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path


def fail(msg: str):
    raise SystemExit(f"FAIL CLOSED: {msg}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flags_flat(r):
    fl = r.get("ipa_flags") or []
    out = []
    for w in fl:
        if isinstance(w, list):
            out.extend(x for x in w if x)
        elif w:
            out.append(w)
    return out


def tiers(r):
    fl = flags_flat(r)
    pf = (r.get("vowels") == "written")
    pc = (r.get("n_vowel_guess") == 0)
    pfl = ("vowel_guess" not in fl and "mater_guess" not in fl)
    return pf, pc, pfl, (pf and pc and pfl)


def process(path: Path):
    rows_in, kept = 0, []
    mismatch = 0
    mismatch_examples = []
    by_field = by_strict = 0
    vowels_values = collections.Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows_in += 1
        vowels_values[str(r.get("vowels"))] += 1
        pf, pc, pfl, primary = tiers(r)
        if not (pf == pc == pfl):
            mismatch += 1
            if len(mismatch_examples) < 5:
                mismatch_examples.append(r.get("filename"))
        by_field += int(pf)
        by_strict += int(primary)
        if pf:
            kept.append(r)
    if mismatch:
        fail(f"{path}: {mismatch} rows where vowels-written disagrees with "
             f"n_vowel_guess/flags (e.g. {mismatch_examples})")
    if by_field != by_strict:
        fail(f"{path}: by-field {by_field} != strict-primary {by_strict}")
    missing = sorted(r["filename"] for r in kept if not os.path.exists(r.get("audio", "")))
    if missing:
        fail(f"{path}: {len(missing)} kept rows with missing audio (e.g. {missing[:5]})")
    return kept, {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": rows_in,
        "vowels_field_values": dict(sorted(vowels_values.items())),
        "written_by_field": by_field,
        "primary_strict": by_strict,
        "tier_conjunct_mismatches": mismatch,
        "kept_rows": len(kept),
        "kept_speakers": len({str(r.get("speaker")) for r in kept}),
        "kept_duration_field_seconds_sum": round(
            sum(float(r.get("duration") or 0) for r in kept), 3),
        "kept_audio_missing": missing,
        "kept_languages": dict(sorted(collections.Counter(
            str(r.get("language")) for r in kept).items())),
        "kept_speaker_row_counts_top5": [
            {"speaker": s, "rows": n} for s, n in
            collections.Counter(str(r.get("speaker")) for r in kept).most_common(5)],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ar v2 written-vowels primary-tier filter")
    ap.add_argument("--train-full", required=True)
    ap.add_argument("--heldout-all", required=True)
    ap.add_argument("--out-train", required=True)
    ap.add_argument("--out-heldout", required=True)
    ap.add_argument("--receipt", required=True)
    args = ap.parse_args(argv)

    kept_tr, info_tr = process(Path(args.train_full))
    kept_ho, info_ho = process(Path(args.heldout_all))

    outputs = {}
    for tag, kept, out_s in (("train_written", kept_tr, args.out_train),
                             ("heldout_written", kept_ho, args.out_heldout)):
        out = Path(out_s)
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        outputs[tag] = {"basename": out.name,
                        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "rows": len(kept),
                        "distinct_filenames": len({r["filename"] for r in kept}),
                        "duplicate_filename_rows": len(kept) - len({r["filename"] for r in kept})}
        if outputs[tag]["duplicate_filename_rows"]:
            fail(f"{out}: duplicate filenames in filtered output")

    receipt = {
        "schema": "upb-ar-written-filter/1",
        "rule": {
            "keep": 'vowels == "written" (primary tier)',
            "primary_strict": 'vowels=="written" and n_vowel_guess==0 and '
                              'no vowel_guess/mater_guess in flattened ipa_flags',
            "tier_source": "reviews/20261219_arprep/arprep_recount.py (arflr/arflr2 definitions)",
            "asserted": "field/count/flags conjuncts coincide on every row (fail-closed)",
            "order": "original manifest row order preserved",
        },
        "builder_sha256": sha256_file(Path(__file__).resolve()),
        "inputs": {"train_full_v2": info_tr, "heldout_all_v2": info_ho},
        "outputs": outputs,
    }
    rec = Path(args.receipt)
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps(receipt, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                   encoding="utf-8")
    print("train_full written", len(kept_tr), "heldout written", len(kept_ho))
    print("outputs", outputs)
    print("receipt", str(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
