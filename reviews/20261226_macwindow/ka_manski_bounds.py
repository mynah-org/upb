#!/usr/bin/env python3
"""Manski worst-case bounds + donor-vs-FS0 Fisher summaries for the ka dose readouts.

Stdlib only. Reads the LOCAL receipted readout JSONs
(readout_{parent,d100,d250,d500,d1000,fs0_d*,fs0ar_d1000,ar2_d1000}_v1.json)
from ../20261225_phonetic/ by default (override: argv[1] = directory), and
prints, per place (lab/vel primary; cor EXPLORATORY per PREREG_V2):

  1. Aligned EJ recall (point + Wilson 95% CI, recomputed and cross-checked
     against the JSON receipt).
  2. Manski worst-case recall bounds over the unaligned items.
  3. Donor-vs-FS0 Fisher exact (two-sided) p-values at matched doses,
     plus the point delta. Fisher is a token-level descriptive test only;
     it does NOT substitute for the preregistered paired sentence-cluster
     bootstrap leg (PREREG_V2 sec H1: delta CI-lo >= +.20).

Coverage semantics (from reviews/20261225_phonetic/ka_readout.py:191-192):
  coverage = n_items_aligned / len(traces) = 57/100 = 0.57, identical at
  every dose. Token counts per (place, class) are identical across doses,
  i.e. one paired aligned set. The JSON "n_items" field equals
  n_items_aligned (incremented only after a successful Viterbi alignment).

Manski denominator assumption (stated, not hidden):
  Without any assumption on how many EJ tokens sit in the 43 unaligned
  items, the worst-case bounds on full-panel recall are vacuous ([0, 1]):
  the unaligned token count is unbounded a priori. The bounds below use
  ALIGNED-TOKEN DENSITY EXTRAPOLATION: unaligned items are assumed to
  carry EJ tokens at the same per-item density as aligned items,
      m(s) = s * n_aligned_EJ * (1 - cov) / cov        (expected count)
  with sensitivity multiplier s in {0.5, 1.0, 1.5, 2.0} (s=1 is the
  density-matched case; s=0 reproduces the aligned-only point estimate
  and is shown only as the degenerate endpoint, NOT as a bound).
  Worst case over the m(s) unaligned EJ tokens:
      lo = k / (n + m)          (every unaligned EJ missed)
      hi = (k + m) / (n + m)    (every unaligned EJ hit)
  Delta bounds donor-minus-FS0 take independent worst cases
  (lo_d - hi_f, hi_d - lo_f); the unaligned items are the same items in
  both arms, so a paired worst case would be tighter -- the independent
  version is the conservative, assumption-light choice and is labelled
  as such. Fractional m is an expected count; integer-m bounds at s=1
  differ by <0.01 throughout (not tabulated).

LAN VARIANT REQUIRED (paired sentence-cluster bootstrap) -- NOT computed
here, because the readout JSONs carry only aggregate rates/CIs/medians,
no per-token scores. Do not fabricate bootstrap numbers from aggregates.
On the worker, dump one row per scored token from the readout extractor:
    {item_id, sentence_id, place, cls (EJ/ASP/VOI), score, thr,
     checkpoint, gen_seed}
then, per (dose, place), resample SENTENCES (clusters) with replacement --
all tokens of a sampled sentence enter together, paired identically for
donor and FS0 -- recompute recall_donor - recall_FS0 per replicate
(>=10000 replicates, fixed seed recorded), and report the percentile CI;
the preregistered leg is CI-lo >= +.20 at the H1 doses. The same dump
supports the FA legs and the Manski sensitivity per sentence cluster.
Until that dump exists, every delta claim stays at point-estimate level.

usage: python3 ka_manski_bounds.py [readout_dir]
"""

import json
import math
import sys
from pathlib import Path

PLACES = ("lab", "vel", "cor")  # cor = exploratory (PREREG_V2 claim ceiling)
SENS = (0.5, 1.0, 1.5, 2.0)
DOSES = (100, 250, 500, 1000)


def load(d: Path, name: str):
    return json.loads((d / name).read_text())


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def fisher_two_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher exact p for [[k1, n1-k1], [k2, n2-k2]] (fixed margins)."""
    if n1 == 0 or n2 == 0:
        return float("nan")
    N, K, n = n1 + n2, k1 + k2, n1
    def pmf(x):
        return math.comb(K, x) * math.comb(N - K, n - x) / math.comb(N, n)
    lo, hi = max(0, n - (N - K)), min(K, n)
    p_obs = pmf(k1)
    return sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p_obs * (1 + 1e-9))


def hits(cell: dict) -> int:
    return int(round(cell["rate"] * cell["n"]))


def manski(k: int, n: int, cov: float, s: float):
    m = s * n * (1 - cov) / cov
    return k / (n + m), (k + m) / (n + m), m


def main():
    here = Path(__file__).resolve().parent
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "20261225_phonetic"
    parent = load(d, "readout_parent_v1.json")
    donor = {dose: load(d, f"readout_d{dose}_v1.json") for dose in DOSES}
    fs0 = {dose: load(d, f"readout_fs0_d{dose}_v1.json") for dose in DOSES}
    extra = {"fs0ar1000": load(d, "readout_fs0ar_d1000_v1.json"),
             "ar2_1000": load(d, "readout_ar2_d1000_v1.json")}

    cov = parent["coverage"]
    n_items = int(round(parent["n_items_aligned"] / cov))
    print(f"ka Manski/Fisher summary -- source dir: {d}")
    print(f"coverage={cov:.2f}  aligned items={parent['n_items_aligned']}/{n_items}"
          f"  unaligned={n_items - parent['n_items_aligned']} items")
    # paired-set invariant: token n identical across arms/doses
    for place in PLACES:
        ns = {(parent[place][c]["n"]) for c in ("EJ", "ASP", "VOI")}
        for dose in DOSES:
            for tag, arm in (("donor", donor[dose]), ("fs0", fs0[dose])):
                assert all(arm[place][c]["n"] == parent[place][c]["n"]
                           for c in ("EJ", "ASP", "VOI")), (place, dose, tag)
        print(f"  paired token-n invariant OK: {place} "
              + " ".join(f"{c}={parent[place][c]['n']}" for c in ("EJ", "ASP", "VOI")))

    print("\n== EJ recall: aligned point (Wilson95) and Manski bounds (density s=1) ==")
    print(f"{'arm':<12}{'place':<6}{'k/n':<9}{'point':<8}{'Wilson95':<17}{'Manski lo-hi (s=1)':<20}{'m(s=1)'}")
    arms = [("parent", parent)] + [(f"donor{d}", donor[d]) for d in DOSES] \
        + [(f"fs0-{d}", fs0[d]) for d in DOSES] + list(extra.items())
    for name, arm in arms:
        for place in PLACES:
            cell = arm[place]["EJ"]
            k, n = hits(cell), cell["n"]
            w = wilson(k, n)
            rec = cell["wilson95"]
            assert abs(w[0] - rec[0]) < 5e-4 and abs(w[1] - rec[1]) < 5e-4, (name, place)
            lo, hi, m = manski(k, n, cov, 1.0)
            tag = " *" if place == "cor" else ""
            print(f"{name:<12}{place+tag:<6}{k}/{n:<6}{cell['rate']:<8.3f}"
                  f"[{w[0]:.3f},{w[1]:.3f}]".ljust(12 + 6 + 9 + 8) +
                  f"[{lo:.3f},{hi:.3f}]".ljust(20) + f"{m:.1f}")
    print("  * coronal exploratory (codec-tier measurer below gates, PREREG_V2).")
    print("  Wilson recomputation cross-checked vs JSON receipts: OK (asserted).")

    print("\n== Manski sensitivity: EJ recall bounds by density multiplier s ==")
    hdr = " ".join(f"s={s:<14}" for s in SENS)
    print(f"{'arm/place':<16}{hdr}")
    for name, arm in arms:
        for place in ("lab", "vel"):
            cell = arm[place]["EJ"]
            k, n = hits(cell), cell["n"]
            cells = []
            for s in SENS:
                lo, hi, _ = manski(k, n, cov, s)
                cells.append(f"[{lo:.3f},{hi:.3f}]".ljust(15))
            print(f"{name+'/'+place:<16}" + " ".join(cells))
    print("  s=0 (aligned-only point, not a bound) omitted; unbounded-density Manski = [0,1] vacuous.")

    print("\n== Donor vs FS0 (matched dose): delta point, Manski delta bounds, Fisher ==")
    print(f"{'dose':<6}{'place':<7}{'donor k/n':<11}{'fs0 k/n':<9}{'delta':<8}"
          f"{'Manski delta s=1':<19}{'Manski delta s=2':<19}{'Fisher p (2-sided)'}")
    for dose in DOSES:
        for place in PLACES:
            dc, fc = donor[dose][place]["EJ"], fs0[dose][place]["EJ"]
            kd, kf = hits(dc), hits(fc)
            out = []
            for s in (1.0, 2.0):
                lo_d, hi_d, _ = manski(kd, dc["n"], cov, s)
                lo_f, hi_f, _ = manski(kf, fc["n"], cov, s)
                out.append(f"[{lo_d-hi_f:+.3f},{hi_d-lo_f:+.3f}]")
            p = fisher_two_sided(kd, dc["n"], kf, fc["n"])
            tag = " *" if place == "cor" else ""
            print(f"{dose:<6}{place+tag:<7}{kd}/{dc['n']:<8}{kf}/{fc['n']:<6}"
                  f"{dc['rate']-fc['rate']:+.3f}   {out[0]:<18}{out[1]:<18} p={p:.4f}")
    print("  Fisher is unpaired token-level; registered leg is paired sentence-cluster"
          " bootstrap CI-lo >= +.20 (see docstring; not computable from these JSONs).")
    # supplementary: donor1000 vs fs0ar1000 (unmatched replay recipe, descriptive only)
    for place in ("lab", "vel"):
        dc = donor[1000][place]["EJ"]
        ec = extra["fs0ar1000"][place]["EJ"]
        p = fisher_two_sided(hits(dc), dc["n"], hits(ec), ec["n"])
        print(f"  suppl. donor1000 vs fs0ar1000 {place}: {hits(dc)}/{dc['n']} vs "
              f"{hits(ec)}/{ec['n']}, delta {dc['rate']-ec['rate']:+.3f}, Fisher p={p:.4f}"
              " (different replay recipe; not the registered FS0 control)")

    print("\n== NOT computed (needs LAN per-token dump; see docstring) ==")
    print("  paired sentence-cluster bootstrap CI for delta (preregistered CI-lo >= +.20 leg)")
    print("  ASP/VOI false-alarm Manski bounds and cluster CIs")
    print("  * coronal rows exploratory throughout.")


if __name__ == "__main__":
    main()
