#!/usr/bin/env python3
"""Independent post-hoc audit of replay_cov25.jsonl (separate code path from
build_cov25.py): JSONL parse, unique filenames, per-language counts, subset
of the deduped source, sha256(filename) output order, required fields."""
import collections
import hashlib
import json
import sys
from pathlib import Path

src_path, cov_path = Path(sys.argv[1]), Path(sys.argv[2])
expected = {"cs": 85, "de": 121, "en": 82, "hi": 71, "it": 94, "sw": 90, "xh": 18, "yo": 86}

def load(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

src, cov = load(src_path), load(cov_path)
src_fns = []
seen = set()
for r in src:
    if r["filename"] not in seen:
        seen.add(r["filename"])
        src_fns.append(r["filename"])
cov_fns = [r["filename"] for r in cov]
counts = dict(sorted(collections.Counter(r["language"] for r in cov).items()))
shas = [hashlib.sha256(fn.encode()).hexdigest() for fn in cov_fns]
checks = {
    "rows": len(cov),
    "all_json_parse": True,
    "filenames_unique": len(set(cov_fns)) == len(cov_fns),
    "counts_match_expected": counts == expected,
    "counts": counts,
    "all_in_deduped_source": set(cov_fns) <= set(src_fns),
    "sorted_by_sha256_filename": shas == sorted(shas),
    "all_rows_have_filename_ipa_language_duration": all(
        all(k in r and r[k] not in (None, "") for k in ("filename", "ipa", "language", "duration"))
        for r in cov),
    "languages": sorted(counts),
}
print(json.dumps(checks, indent=1, sort_keys=True))
ok = (checks["filenames_unique"] and checks["counts_match_expected"]
      and checks["all_in_deduped_source"] and checks["sorted_by_sha256_filename"]
      and checks["all_rows_have_filename_ipa_language_duration"] and checks["rows"] == 647)
print("AUDIT_PASS" if ok else "AUDIT_FAIL")
sys.exit(0 if ok else 1)
