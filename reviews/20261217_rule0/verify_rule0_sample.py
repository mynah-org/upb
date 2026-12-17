#!/usr/bin/env python3
"""Independent property check of rule0_de100.jsonl (CPU, read-only, dgx).

Re-derives the expected sample from the replay DE slice by a naive path
(unique filenames -> sha256(filename) order -> first 100) and compares
filename sets; checks every sampled row's audio/prompt files exist, prompt
!= target, prompt speaker == row speaker (by filename prefix), prompt ipa
differs from target ipa (mate looked up in the DE slice by audio path),
durations in [0,30], languages all de, filenames unique. Prints JSON.
"""
import hashlib
import json
import os
import sys
from collections import Counter

REPLAY = "/home/gabriele/upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl"
SAMPLE = "/home/gabriele/upb-runtime/staging-rule0/rule0_de100.jsonl"
EVAL_MANIFEST = "/home/gabriele/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl"


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def main() -> int:
    sample = load(SAMPLE)
    de = [r for r in load(REPLAY) if str(r.get("language")) == "de"]
    uniq = {}
    for r in de:
        uniq.setdefault(str(r["filename"]), r)
    expected = sorted(uniq, key=lambda fn: (hashlib.sha256(fn.encode()).hexdigest(), fn))[:100]
    got = [str(r["filename"]) for r in sample]
    by_audio = {os.path.realpath(str(r["audio"])): r for r in de}
    problems = []
    for r in sample:
        if str(r.get("language")) != "de":
            problems.append(f"{r.get('filename')}: language")
        if not (0 <= float(r["duration"]) <= 30):
            problems.append(f"{r.get('filename')}: duration")
        if not os.path.isfile(str(r["audio"])):
            problems.append(f"{r.get('filename')}: audio missing")
        pa = str(r.get("prompt_audio") or "")
        if not pa or not os.path.isfile(pa):
            problems.append(f"{r.get('filename')}: prompt missing")
            continue
        if os.path.realpath(pa) == os.path.realpath(str(r["audio"])):
            problems.append(f"{r.get('filename')}: prompt==target")
        mate = by_audio.get(os.path.realpath(pa))
        if mate is None:
            problems.append(f"{r.get('filename')}: prompt not in DE slice")
        elif str(mate["ipa"]).strip() == str(r["ipa"]).strip():
            problems.append(f"{r.get('filename')}: prompt ipa == target ipa")
        if str(mate.get("speaker")) != str(r.get("speaker")):
            problems.append(f"{r.get('filename')}: prompt speaker mismatch")
    ev = load(EVAL_MANIFEST)
    out = {
        "sample_rows": len(sample),
        "filenames_unique": len(set(got)),
        "filename_set_equals_first100_unique_by_sha256": set(got) == set(expected),
        "sample_file_order_is_sha256_order": got == sorted(got, key=lambda fn: hashlib.sha256(fn.encode()).hexdigest()),
        "problems": problems,
        "speakers": len({str(r["speaker"]) for r in sample}),
        "eval_manifest_rows": len(ev),
        "eval_manifest_total_duration_s": round(sum(float(r["duration"]) for r in ev), 1),
        "sample_total_duration_s": round(sum(float(r["duration"]) for r in sample), 1),
        "eval_manifest_duration_min_max": [min(float(r["duration"]) for r in ev), max(float(r["duration"]) for r in ev)],
    }
    print(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True))
    return 0 if not problems and out["filename_set_equals_first100_unique_by_sha256"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
