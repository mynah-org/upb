#!/usr/bin/env python3
"""Tier + per-speaker aggregates from per-item real-speech hypotheses.

Tiers (nested): strict (written & no *guess flag) < primary (vowels written)
< expanded (no vowel_guess flag). Pooled PER = total edits / total ref symbols
(upb_iface.metrics.error_rate definition); mean-utt PER and its bootstrap CI95
use metrics.bootstrap_ci (seed 0, as in score_recognition.summarise).
Usage: aggregate_items.py ITEMS.jsonl OUT.json
"""
import collections
import importlib.util
import json
import sys
from pathlib import Path

METRICS = Path.home() / "fable-upb-staging/fable-experiments/upb_iface/metrics.py"


def summarise(items):
    spec = importlib.util.spec_from_file_location("arflr_metrics", METRICS)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    pairs = [(list(x["ref"]), list(x["hyp"])) for x in items]
    per_utt = [x["per_utt"] for x in items]
    lo, hi = m.bootstrap_ci(per_utt)
    return {"n_utts": len(items), "edits": sum(x["edits"] for x in items),
            "ref_symbols": sum(x["ref_len"] for x in items),
            "per_pooled": m.error_rate(pairs),
            "per_mean_utt": sum(per_utt) / max(1, len(per_utt)),
            "ci95_mean_utt": [lo, hi],
            "speakers": len({x["speaker"] for x in items})}


def main():
    items = [json.loads(l) for l in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if l.strip()]

    def is_written(x):
        return x["vowels"] == "written" and x["n_vowel_guess"] == 0 and not x["has_vowel_guess"]

    tiers = {
        "strict_no_any_guess_51": [x for x in items if is_written(x) and not x["any_guess_flag"]],
        "primary_written": [x for x in items if is_written(x)],
        "expanded_no_vowel_guess": [x for x in items if not x["has_vowel_guess"]],
        "all_scored_union": items,
    }
    by_spk = collections.defaultdict(list)
    for x in tiers["primary_written"]:
        by_spk[x["speaker"]].append(x)
    per_speaker = []
    for spk, xs in sorted(by_spk.items()):
        s = summarise(xs)
        per_speaker.append({"speaker": spk, **s})
    out = {"tiers": {k: summarise(v) for k, v in tiers.items()},
           "per_speaker_primary": per_speaker,
           "worst_utts_primary": sorted(
               ({"filename": x["filename"], "speaker": x["speaker"], "per_utt": x["per_utt"],
                 "edits": x["edits"], "ref_len": x["ref_len"]} for x in tiers["primary_written"]),
               key=lambda z: -z["per_utt"])[:10]}
    Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
