#!/usr/bin/env python3
"""Tier + per-speaker aggregates from per-item real-speech hypotheses (arflr2).

Tiers (nested): strict (written & no *guess flag) < primary (vowels written)
< expanded (no vowel_guess flag). Pooled PER = total edits / total ref symbols
(upb_iface.metrics.error_rate definition); mean-utt PER and its bootstrap CI95
use metrics.bootstrap_ci (seed 0, B=2000, exactly as in score_recognition and
as in arflr's aggregate_items.py).

New vs arflr aggregate_items.py: SPEAKER-CLUSTER bootstrap CIs.
Speakers are resampled with replacement (all of a drawn speaker's utterances
enter together, with multiplicity); the statistic (mean-utt PER and pooled
PER) is recomputed per replicate. B=10000, seed 0, percentile interval with
the same index convention as metrics.bootstrap_ci
(sorted[int(B*0.025)], sorted[min(B-1, int(B*0.975))]).
Also: optional membership sidecar (subset_membership.csv from
select_subset2.py) splits each tier into the rows already scored by arflr
(in ar_eval) and the incremental rows this expansion adds.

Usage: aggregate_items2.py ITEMS.jsonl OUT.json [MEMBERSHIP.csv] [OUTDIR]
Writes OUT.json plus items.csv, per_speaker_primary.csv,
per_speaker_strict.csv, tiers.csv in OUTDIR (default: OUT.json's directory).
"""
import collections
import csv
import importlib.util
import json
import random
import sys
from pathlib import Path

METRICS = Path.home() / "fable-upb-staging/fable-experiments/upb_iface/metrics.py"
CLUSTER_B = 10000
CLUSTER_SEED = 0


def load_metrics():
    spec = importlib.util.spec_from_file_location("arflr2_metrics", METRICS)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cluster_bootstrap_ci(items, b=CLUSTER_B, seed=CLUSTER_SEED):
    """Percentile CIs resampling speakers (clusters) with replacement."""
    by_spk = collections.defaultdict(list)
    for x in items:
        by_spk[x["speaker"]].append(x)
    spks = sorted(by_spk)
    agg = [(len(by_spk[s]), sum(y["per_utt"] for y in by_spk[s]),
            sum(y["edits"] for y in by_spk[s]), sum(y["ref_len"] for y in by_spk[s])) for s in spks]
    rng = random.Random(seed)
    means, pooleds = [], []
    k = len(agg)
    for _ in range(b):
        n_u = s_per = s_ed = s_ref = 0
        for _i in range(k):
            c_n, c_per, c_ed, c_ref = agg[rng.randrange(k)]
            n_u += c_n; s_per += c_per; s_ed += c_ed; s_ref += c_ref
        means.append(s_per / max(1, n_u))
        pooleds.append(s_ed / s_ref if s_ref else float("nan"))
    means.sort(); pooleds.sort()
    lo_i, hi_i = int(b * 0.025), min(b - 1, int(b * 0.975))
    return {"cluster_ci95_mean_utt": [means[lo_i], means[hi_i]],
            "cluster_ci95_pooled": [pooleds[lo_i], pooleds[hi_i]],
            "cluster_bootstrap_B": b, "cluster_bootstrap_seed": seed}


def summarise(items, m, cluster=False):
    pairs = [(list(x["ref"]), list(x["hyp"])) for x in items]
    per_utt = [x["per_utt"] for x in items]
    lo, hi = m.bootstrap_ci(per_utt)
    out = {"n_utts": len(items), "edits": sum(x["edits"] for x in items),
           "ref_symbols": sum(x["ref_len"] for x in items),
           "per_pooled": m.error_rate(pairs),
           "per_mean_utt": sum(per_utt) / max(1, len(per_utt)),
           "ci95_mean_utt": [lo, hi],
           "speakers": len({x["speaker"] for x in items}),
           "utts_gt_0.30": sum(1 for p in per_utt if p > 0.30),
           "empty_hyp": sum(1 for x in items if not x["hyp"])}
    if cluster and items:
        out.update(cluster_bootstrap_ci(items))
    return out


def main():
    m = load_metrics()
    items = [json.loads(l) for l in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if l.strip()]
    out_json = Path(sys.argv[2])
    membership = {}
    if len(sys.argv) > 3 and sys.argv[3] != "-":
        with open(sys.argv[3], newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                membership[row["filename"]] = row
    outdir = Path(sys.argv[4]) if len(sys.argv) > 4 else out_json.parent
    outdir.mkdir(parents=True, exist_ok=True)

    def is_written(x):
        return x["vowels"] == "written" and x["n_vowel_guess"] == 0 and not x["has_vowel_guess"]

    tiers = {
        "strict_no_any_guess": [x for x in items if is_written(x) and not x["any_guess_flag"]],
        "primary_written": [x for x in items if is_written(x)],
        "expanded_no_vowel_guess": [x for x in items if not x["has_vowel_guess"]],
        "all_scored_union": items,
    }
    if membership:
        tiers["primary_in_ar_eval_arflr60"] = [
            x for x in tiers["primary_written"]
            if membership.get(x["filename"], {}).get("in_ar_eval_primary") == "1"]
        tiers["primary_incremental_beyond_ar_eval"] = [
            x for x in tiers["primary_written"] if x not in tiers["primary_in_ar_eval_arflr60"]]
        tiers["expanded_in_ar_eval_arflr62"] = [
            x for x in tiers["expanded_no_vowel_guess"]
            if membership.get(x["filename"], {}).get("in_ar_eval_expanded") == "1"]
        tiers["expanded_incremental_beyond_ar_eval"] = [
            x for x in tiers["expanded_no_vowel_guess"] if x not in tiers["expanded_in_ar_eval_arflr62"]]

    tier_summaries = {k: summarise(v, m, cluster=True) for k, v in tiers.items()}

    def per_speaker(rows):
        by_spk = collections.defaultdict(list)
        for x in rows:
            by_spk[x["speaker"]].append(x)
        return [{"speaker": spk, **summarise(xs, m)} for spk, xs in sorted(by_spk.items())]

    ps_primary = per_speaker(tiers["primary_written"])
    ps_strict = per_speaker(tiers["strict_no_any_guess"])
    out = {"tiers": tier_summaries,
           "per_speaker_primary": ps_primary,
           "per_speaker_strict": ps_strict,
           "worst_utts_primary": sorted(
               ({"filename": x["filename"], "speaker": x["speaker"], "per_utt": x["per_utt"],
                 "edits": x["edits"], "ref_len": x["ref_len"]} for x in tiers["primary_written"]),
               key=lambda z: -z["per_utt"])[:10],
           "cluster_bootstrap": {"B": CLUSTER_B, "seed": CLUSTER_SEED,
                                 "method": "speaker-cluster resampling with replacement; percentile interval, metrics.bootstrap_ci index convention"}}
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with open(outdir / "items.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "speaker", "duration_s", "vowels", "n_vowel_guess",
                    "any_guess_flag", "has_vowel_guess", "ref", "hyp", "edits", "ref_len", "per_utt"])
        for x in items:
            w.writerow([x["filename"], x["speaker"], x.get("duration_s"), x.get("vowels"),
                        x.get("n_vowel_guess"), x.get("any_guess_flag"), x.get("has_vowel_guess"),
                        x["ref"], x["hyp"], x["edits"], x["ref_len"], x["per_utt"]])
    for name, rows in (("per_speaker_primary.csv", ps_primary), ("per_speaker_strict.csv", ps_strict)):
        with open(outdir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["speaker", "n_utts", "edits", "ref_symbols", "per_pooled", "per_mean_utt", "ci95_lo", "ci95_hi"])
            for r in rows:
                w.writerow([r["speaker"], r["n_utts"], r["edits"], r["ref_symbols"],
                            r["per_pooled"], r["per_mean_utt"], r["ci95_mean_utt"][0], r["ci95_mean_utt"][1]])
    with open(outdir / "tiers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tier", "n_utts", "speakers", "edits", "ref_symbols", "per_pooled", "per_mean_utt",
                    "utt_ci95_lo", "utt_ci95_hi", "cluster_ci95_mean_lo", "cluster_ci95_mean_hi",
                    "cluster_ci95_pooled_lo", "cluster_ci95_pooled_hi", "utts_gt_0.30", "empty_hyp"])
        for k, s in tier_summaries.items():
            w.writerow([k, s["n_utts"], s["speakers"], s["edits"], s["ref_symbols"], s["per_pooled"],
                        s["per_mean_utt"], s["ci95_mean_utt"][0], s["ci95_mean_utt"][1],
                        s["cluster_ci95_mean_utt"][0], s["cluster_ci95_mean_utt"][1],
                        s["cluster_ci95_pooled"][0], s["cluster_ci95_pooled"][1],
                        s["utts_gt_0.30"], s["empty_hyp"]])
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
