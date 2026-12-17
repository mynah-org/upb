#!/usr/bin/env python3
"""Rule-0 DE slice inspection (CPU, read-only except the JSON it prints).

Reads the seqrep replay manifest and the de_dose pools on dgx and reports:
per-language counts, DE-row field completeness, duration/speaker stats,
speaker-mate feasibility inside the DE slice (the evaluator's assign_prompts
rule with pool = full DE slice), and filename/audio/ipa/speaker overlaps
between the DE slice and each de_dose pool. Prints one JSON to stdout.
No writes. Run via $UPB_STAGE/cpu.sh on dgx.
"""
import hashlib
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

REPLAY = "/home/gabriele/upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl"
DEDOSE = "/home/gabriele/upb-runtime/exp/s1/de_dose"


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    replay = load(REPLAY)
    de = [r for r in replay if str(r.get("language")) == "de"]
    out = {
        "replay_sha256": sha(REPLAY),
        "replay_rows": len(replay),
        "replay_by_language": dict(sorted(Counter(str(r.get("language")) for r in replay).items())),
        "de_rows": len(de),
    }
    req = ["filename", "audio", "ipa", "language", "duration", "speaker", "prompt_audio"]
    out["de_missing_fields"] = {
        k: sum(1 for r in de if r.get(k) in (None, "")) for k in req
    }
    keys = Counter()
    for r in de:
        for k in r:
            keys[k] += 1
    out["de_field_presence"] = dict(sorted(keys.items()))
    out["de_split_values"] = dict(Counter(str(r.get("split")) for r in de))
    out["de_self_prompt_values"] = dict(Counter(str(r.get("self_prompt")) for r in de))
    fn = [str(r.get("filename")) for r in de]
    out["de_filename_unique"] = len(set(fn))
    out["de_filename_duplicates"] = len(fn) - len(set(fn))
    durs = [float(r["duration"]) for r in de if isinstance(r.get("duration"), (int, float))]
    out["de_duration"] = {
        "n": len(durs), "min": min(durs), "max": max(durs),
        "mean": round(statistics.fmean(durs), 3),
        "median": statistics.median(durs),
        "gt_30": sum(1 for d in durs if d > 30), "gt_20": sum(1 for d in durs if d > 20),
        "lt_2": sum(1 for d in durs if d < 2),
    }
    spk = Counter(str(r.get("speaker")) for r in de)
    out["de_speakers"] = {"n": len(spk), "rows_per_speaker_min": min(spk.values()),
                          "rows_per_speaker_max": max(spk.values()),
                          "speakers_with_1_row": sum(1 for v in spk.values() if v == 1),
                          "speakers_with_ge2_rows": sum(1 for v in spk.values() if v >= 2)}
    out["de_audio_exists"] = sum(1 for r in de if os.path.isfile(str(r.get("audio", ""))))
    out["de_ipa_empty"] = sum(1 for r in de if not str(r.get("ipa", "")).strip())
    out["de_rows_with_cedilla_in_ipa"] = sum(1 for r in de if "ç" in str(r.get("ipa", "")))
    # speaker-mate feasibility: evaluator assign_prompts rule, pool = full DE slice
    by_spk = defaultdict(list)
    for r in de:
        by_spk[str(r.get("speaker"))].append(r)
    mateable = 0
    for r in de:
        mates = [m for m in by_spk[str(r.get("speaker"))]
                 if os.path.realpath(str(m["audio"])) != os.path.realpath(str(r["audio"]))
                 and str(m["ipa"]).strip() != str(r["ipa"]).strip()]
        if mates:
            mateable += 1
    out["de_rows_with_speaker_mate_in_de_slice"] = mateable
    # overlaps with de_dose pools
    de_fn = set(fn)
    de_audio = {os.path.realpath(str(r["audio"])) for r in de if r.get("audio")}
    de_ipa = {str(r.get("ipa", "")).strip() for r in de}
    de_spk = set(spk)
    overlaps = {}
    for name in ("R1", "R2", "P1", "P2", "dev", "eval", "eval_manifest"):
        p = os.path.join(DEDOSE, name + ".jsonl")
        try:
            rows = load(p)
        except FileNotFoundError:
            continue
        overlaps[name] = {
            "rows": len(rows),
            "filename_overlap": len(de_fn & {str(r.get("filename")) for r in rows}),
            "audio_overlap": len(de_audio & {os.path.realpath(str(r.get("audio"))) for r in rows if r.get("audio")}),
            "ipa_overlap": len(de_ipa & {str(r.get("ipa", "")).strip() for r in rows}),
            "speaker_overlap": len(de_spk & {str(r.get("speaker")) for r in rows}),
            "sha256": sha(p),
        }
    out["overlaps_de_slice_vs"] = overlaps
    ordered = sorted(de, key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())
    out["de_first5_by_sha256_filename"] = [str(r["filename"]) for r in ordered[:5]]
    print(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
