#!/usr/bin/env python3
"""R1 (NEG-15) strict-coverage recomputation over existing oracle spans.

Spec: reviews/20261229_night/negatives/NEGATIVES_AUDIT.md §5 R1(ii).
For each oracle row's natural-stop alignment (nat_align.end_frame_by_phone),
a row is strict-complete at sensitivity k iff reached_idx == L-1 AND the
final-phone span (end[L-1] - end[L-2], recogniser frames) is >= k.
k in {1, 2, 4} (spec primary k=2 == 40 ms). Rows with L<2 or a negative
final span are abstentions, reported as their own cell with worst-case
bounds (all-abstain-incomplete / all-abstain-complete).

Controls (fail-closed): complete-band rows are the on-time controls;
their strict-complete rate at k=2 must be >= 0.80 or the whole run is
INCONCLUSIVE-measurer and no trigger number is reported as a verdict.

Falsification (spec): if >=50% of premature-band rows are genuinely
incomplete under strict coverage at k=2 (point estimate; Wilson upper
bound reported), the zero-premature-headroom premise reopens.
Missing/unknown band or align -> explicit abstention, never dropped silently.
Deterministic JSON out. usage: r1_strict_coverage.py ORACLE.json OUT.json
"""
import json
import math
import sys
from collections import Counter


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def classify(row, k):
    al = row.get("nat_align") or {}
    spans = al.get("end_frame_by_phone") or {}
    L = al.get("n_phones")
    reached = al.get("reached_idx")
    if not isinstance(L, int) or L < 1 or not isinstance(reached, int):
        return "abstain_no_align"
    if L < 2:
        return "abstain_single_phone"
    last = spans.get(str(L - 1))
    prev = spans.get(str(L - 2))
    if last is None or prev is None:
        return "abstain_missing_span"
    final_span = int(last) - int(prev)
    if final_span < 0:
        return "abstain_negative_span"
    if reached == L - 1 and final_span >= k:
        return "strict_complete"
    return "strict_incomplete"


def band_block(rows, band, k=2):
    sel = [r for r in rows if r.get("band") == band]
    c = Counter(classify(r, k) for r in sel)
    n = len(sel)
    comp = c.get("strict_complete", 0)
    incomp = c.get("strict_incomplete", 0)
    abst = n - comp - incomp
    return {
        "n": n, "strict_complete": comp, "strict_incomplete": incomp,
        "abstain": abst, "abstain_reasons": {k2: v for k2, v in c.items() if k2.startswith("abstain")},
        "frac_incomplete_of_decided": (round(incomp / (comp + incomp), 4) if comp + incomp else None),
        "wilson95_incomplete_of_decided": wilson(incomp, comp + incomp),
        "worst_case_bounds_incomplete_frac": [round(incomp / n, 4) if n else None,
                                              round((incomp + abst) / n, 4) if n else None],
    }


def main():
    d = json.load(open(sys.argv[1]))
    rows = d.get("rows") or []
    out = {"source": sys.argv[1], "schema_rows": len(rows),
           "bands_present": sorted({str(r.get("band")) for r in rows})}
    for k in (1, 2, 4):
        out[f"k{k}"] = {b: band_block(rows, b, k) for b in ("premature", "complete", "late")}
    ctrl = out["k2"]["complete"]
    decided = ctrl["strict_complete"] + ctrl["strict_incomplete"]
    ctrl_rate = (ctrl["strict_complete"] / decided) if decided else None
    out["control_gate"] = {"complete_band_strict_complete_rate_k2": ctrl_rate,
                           "pass_ge_0.80": bool(ctrl_rate is not None and ctrl_rate >= 0.80)}
    prem = out["k2"]["premature"]
    out["verdict_inputs"] = {
        "premature_frac_incomplete_k2_decided": prem["frac_incomplete_of_decided"],
        "premature_wilson95": prem["wilson95_incomplete_of_decided"],
        "premise_reopens_if_ge_0.50": bool(
            out["control_gate"]["pass_ge_0.80"]
            and prem["frac_incomplete_of_decided"] is not None
            and prem["frac_incomplete_of_decided"] >= 0.50),
        "measurer_inconclusive": not out["control_gate"]["pass_ge_0.80"],
        "note": "Part-A trigger (i) NOT recomputed here (needs S71B stop-frame join); this is R1(ii) only.",
    }
    json.dump(out, open(sys.argv[2], "w"), indent=1, sort_keys=True)
    print(json.dumps(out, indent=1, sort_keys=True)[:2600])
    print("wrote", sys.argv[2])


if __name__ == "__main__":
    main()
