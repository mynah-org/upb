#!/usr/bin/env python3
"""TF v3 (sec.64c) paired-differential analysis from tf_traces.jsonl files.

Usage: tf_v3_analysis.py CELL_F10 CELL_F05 [CELL_F10 CELL_F05 ...]
Each CELL is a tf-out dir containing tf_traces.jsonl (one run:
trim_frac 1.0 or 0.5 with silence continuation). Pairs are formed per
invocation pair of cells on judged items (tend_frames not null and
window_fired not null in both). Reports per pair: uncensored firing
rates, discordant counts (f10-only / f05-only) with exact two-sided
McNemar p, median paired delta-logit at k in {3,6,12} with percentile
bootstrap CI (2000 resamples, seed 20261222), censored counts, and the
sec.64c branch pattern (A1-pattern / A2-pattern / B-pattern /
discordant-by-rate) from the discordant direction. Pure stdlib.
"""
import json
import math
import random
import statistics
import sys
from pathlib import Path


def load_traces(cell_dir):
    p = Path(cell_dir) / "tf_traces.jsonl"
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return {r["filename"]: r for r in rows}


def mcnemar_exact_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def boot_median_ci(vals, seed=20261222, n_boot=2000):
    if not vals:
        return None, None, None
    rng = random.Random(seed)
    meds = []
    for _ in range(n_boot):
        sample = [vals[rng.randrange(len(vals))] for _ in vals]
        meds.append(statistics.median(sample))
    meds.sort()
    lo = meds[int(0.025 * (n_boot - 1))]
    hi = meds[int(0.975 * (n_boot - 1))]
    return statistics.median(vals), lo, hi


def analyse_pair(name, f10, f05):
    common = sorted(set(f10) & set(f05))
    paired = [fn for fn in common
              if f10[fn].get("tend_frames") is not None
              and f05[fn].get("tend_frames") is not None]
    def clipped(r):
        # New traces: trim_requested > trim_len (effective). Legacy
        # smoke traces (pre-clip code): gt_len held the requested
        # length, detectable against gt_len_full.
        req = r.get("trim_requested")
        if req is not None:
            return r.get("trim_len") is not None and req > r["trim_len"]
        return (r.get("gt_len") is not None and r.get("gt_len_full") is not None
                and r["gt_len"] > r["gt_len_full"])

    # Censored windows report window_fired=None and are excluded from
    # the paired denominator (sec.64c as amended after review F3);
    # clipped items (labelled Tend beyond the encoded audio) are
    # likewise excluded and counted (sec.64c clip amendment).
    judged = [fn for fn in paired
              if f10[fn].get("window_fired") is not None
              and f05[fn].get("window_fired") is not None
              and not f10[fn].get("window_censored")
              and not f05[fn].get("window_censored")
              and not clipped(f10[fn]) and not clipped(f05[fn])]
    n_clipped = sum(1 for fn in paired if clipped(f10[fn]) or clipped(f05[fn]))
    both = sum(1 for fn in judged if f10[fn]["window_fired"] and f05[fn]["window_fired"])
    f10_only = sum(1 for fn in judged if f10[fn]["window_fired"] and not f05[fn]["window_fired"])
    f05_only = sum(1 for fn in judged if f05[fn]["window_fired"] and not f10[fn]["window_fired"])
    neither = len(judged) - both - f10_only - f05_only
    cens10 = sum(1 for fn in paired if f10[fn].get("window_censored"))
    cens05 = sum(1 for fn in paired if f05[fn].get("window_censored"))
    out = {
        "pair": name,
        "n_judged_paired": len(judged),
        "n_paired_excluded_censored": len(paired) - len(judged),
        "n_paired_clipped_either_cell": n_clipped,
        "n_both_fire": both,
        "n_f10_only": f10_only,
        "n_f05_only": f05_only,
        "n_neither": neither,
        "mcnemar_exact_p": mcnemar_exact_p(f10_only, f05_only),
        "rate_f10": (both + f10_only) / len(judged) if judged else None,
        "rate_f05": (both + f05_only) / len(judged) if judged else None,
        "n_censored_f10": cens10,
        "n_censored_f05": cens05,
    }
    for k in (3, 6, 12):
        key = f"logit_silence_k{k}"
        deltas = [f10[fn][key] - f05[fn][key] for fn in judged
                  if f10[fn].get(key) is not None and f05[fn].get(key) is not None]
        med, lo, hi = boot_median_ci(deltas)
        out[f"delta_k{k}"] = {"n": len(deltas), "median": med, "ci_lo": lo, "ci_hi": hi}
    if f10_only > 0 and f05_only == 0 and (both + f10_only) > 0:
        out["pattern"] = "A1-pattern (fires at Tend trim only)"
    elif f05_only > 0 and f10_only == 0:
        out["pattern"] = "reverse-discordant (fires at 0.5Tend only)"
    elif both > 0 and f10_only == 0 and f05_only == 0:
        out["pattern"] = "A2-pattern (fires at both trims)"
    elif both == 0 and f10_only == 0 and f05_only == 0:
        out["pattern"] = "B-pattern (fires at neither trim)"
    elif f10_only > 0 and f05_only > 0:
        out["pattern"] = "A2-pattern (fires at both trims; discordant in both directions)"
    else:
        out["pattern"] = "no-firing"
    return out


def main(argv):
    if len(argv) < 2 or len(argv) % 2:
        print(__doc__, file=sys.stderr)
        return 2
    results = []
    for i in range(0, len(argv), 2):
        c10, c05 = argv[i], argv[i + 1]
        name = Path(c10).resolve().parent.name + "/" + Path(c10).name \
            + " vs " + Path(c05).name
        r = analyse_pair(name, load_traces(c10), load_traces(c05))
        r["cell_f10"] = str(c10)
        r["cell_f05"] = str(c05)
        results.append(r)
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
