#!/usr/bin/env python3
"""Independent audit of replay_prop10p.jsonl (separate code path from
build_prop10p.py): JSONL parse, unique filenames, per-language pool and
effective counts (effective computed by an independent group-size rule),
subset/superset relations, sha256 order, required fields, dropped-row
classification, and an independent simulation-validation of the PROP25 /
PROP10 / COV25 reference pools against their trainer-config counts.
Usage: audit_prop10p.py SOURCE PROP10P PROP10 PROP25 COV25
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

TARGETS_EFF = {"cs": 34, "de": 48, "en": 33, "hi": 28,
               "it": 37, "sw": 36, "xh": 7, "yo": 35}
EXPECTED_EFF = {
    "prop25": (647, 629, {"cs": 85, "de": 111, "en": 82, "hi": 71,
                         "it": 86, "sw": 90, "xh": 18, "yo": 86}),
    "prop10": (258, 227, {"cs": 34, "de": 26, "en": 33, "hi": 28,
                         "it": 28, "sw": 36, "xh": 7, "yo": 35}),
    "cov25": (647, 627, {"cs": 85, "de": 107, "en": 82, "hi": 71,
                        "it": 88, "sw": 90, "xh": 18, "yo": 86}),
}


def load(p):
    rows, seen = [], set()
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["filename"] in seen:
            continue
        seen.add(r["filename"])
        rows.append(r)
    return rows


def effective_rows(rows):
    """Independent rule: kept iff self-exempt, or its (language, speaker)
    group in the pool has size >= 2 (filenames are unique)."""
    groups = collections.Counter((str(r["language"]), str(r["speaker"]))
                                 for r in rows)
    kept, dropped = [], []
    for r in rows:
        if r.get("self_prompt") and r.get("prompt_audio"):
            kept.append(r)
        elif groups[(str(r["language"]), str(r["speaker"]))] >= 2:
            kept.append(r)
        else:
            dropped.append(r)
    return kept, dropped


def pool_validation(name, path):
    rows = load(path)
    kept, dropped = effective_rows(rows)
    eff_by = dict(sorted(collections.Counter(r["language"] for r in kept).items()))
    pool_by = dict(sorted(collections.Counter(r["language"] for r in rows).items()))
    _, eff_total, eff_lang = EXPECTED_EFF[name]
    return {"pool": name, "pool_rows": len(rows), "pool_by_language": pool_by,
            "effective_total": len(kept), "effective_by_language": eff_by,
            "dropped": len(dropped),
            "matches_trainer_config": (len(kept) == eff_total and eff_by == eff_lang)}


def main():
    src, new, p10, p25, cov = (load(sys.argv[i]) for i in range(1, 6))
    kept, dropped = effective_rows(new)
    eff_by = dict(sorted(collections.Counter(r["language"] for r in kept).items()))
    pool_by = dict(sorted(collections.Counter(r["language"] for r in new).items()))
    new_fns = [r["filename"] for r in new]
    shas = [hashlib.sha256(fn.encode()).hexdigest() for fn in new_fns]
    src_fns = {r["filename"] for r in src}
    p10_fns = {r["filename"] for r in p10}
    src_groups = collections.Counter((str(r["language"]), str(r["speaker"]))
                                     for r in src)
    dropped_class = collections.Counter(
        "source_singleton_never_rescuable"
        if src_groups[(str(r["language"]), str(r["speaker"]))] == 1
        else "in_pool_singleton"
        for r in dropped)
    audio_missing = [r["filename"] for r in new
                     if not Path(str(r.get("audio", ""))).is_file()]
    prompt_present = [r for r in new if r.get("prompt_audio")]
    prompt_missing = [r["filename"] for r in prompt_present
                      if not Path(str(r.get("prompt_audio"))).is_file()]
    checks = {
        "rows": len(new),
        "pool_by_language": pool_by,
        "effective_by_language": eff_by,
        "targets_effective": TARGETS_EFF,
        "effective_matches_targets": eff_by == TARGETS_EFF,
        "dropped_in_pool": len(dropped),
        "dropped_by_language": dict(sorted(
            collections.Counter(r["language"] for r in dropped).items())),
        "dropped_classification": dict(dropped_class),
        "filenames_unique": len(set(new_fns)) == len(new_fns),
        "all_in_deduped_source": set(new_fns) <= src_fns,
        "superset_of_prop10": p10_fns <= set(new_fns),
        "overlap_with_prop10": len(set(new_fns) & p10_fns),
        "sorted_by_sha256_filename": shas == sorted(shas),
        "all_rows_have_required_fields": all(
            all(k in r and r[k] not in (None, "")
                for k in ("filename", "ipa", "language", "speaker", "audio"))
            for r in new),
        "audio_paths_present": len(new) - len(audio_missing),
        "audio_paths_missing": audio_missing[:5],
        "prompt_audio_present_rows": len(prompt_present),
        "prompt_audio_paths_missing": prompt_missing[:5],
        "max_manifest_duration_s": max(float(r["duration"]) for r in new),
        "rows_duration_over_20s_field": sum(
            1 for r in new if float(r["duration"]) > 20.0),
        "validation_reference_pools": [
            pool_validation("prop25", sys.argv[4]),
            pool_validation("prop10", sys.argv[3]),
            pool_validation("cov25", sys.argv[5])],
    }
    ok = (checks["filenames_unique"] and checks["effective_matches_targets"]
          and checks["all_in_deduped_source"] and checks["superset_of_prop10"]
          and checks["sorted_by_sha256_filename"]
          and checks["all_rows_have_required_fields"]
          and not audio_missing and not prompt_missing
          and all(v["matches_trainer_config"]
                  for v in checks["validation_reference_pools"]))
    print(json.dumps(checks, indent=1, sort_keys=True))
    print("AUDIT_PASS" if ok else "AUDIT_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
