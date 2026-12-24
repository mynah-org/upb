"""A0(iii) prefix-drift diagnosis on existing D2 v3 battery output (PT, lv60).

For candidate scores (p_complete, margin_per_phone, margin_raw, fit_full),
compute separation COMPLETE_REAL vs DROP_LAST1 (AUC via rank statistic) overall
and within length tertiles (n_phones). If p_complete AUC collapses with length
while a margin score does not, v4 should gate on the margin score (or stratify).
Descriptive diagnostic on recorded outputs; no rescoring, no new audio.

usage: python3 prefix_drift_diag.py <battery_out.json>
"""
import json
import sys

import numpy as np


def auc(pos, neg):
    """AUC with tie handling (Mann-Whitney)."""
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else (0.5 if p == q else 0.0)
    return wins / (len(pos) * len(neg))


d = json.load(open(sys.argv[1]))
items = [i for i in d["items"] if i.get("status") == "measured" and i.get("p_complete") is not None]
print(f"measured items: {len(items)}")
scores = ["p_complete", "margin_per_phone", "margin_raw", "fit_full", "expected_missing"]
nph = np.array([i.get("n_phones") or 0 for i in items])
qs = np.quantile(nph, [1/3, 2/3]) if len(nph) else [0, 0]
bins = {"all": items,
        "short": [i for i in items if (i.get("n_phones") or 0) <= qs[0]],
        "mid": [i for i in items if qs[0] < (i.get("n_phones") or 0) <= qs[1]],
        "long": [i for i in items if (i.get("n_phones") or 0) > qs[1]]}
print(f"length tertile cuts: {qs}")
for bname, rows in bins.items():
    pos = {s: [i[s] for i in rows if i["label"] == "COMPLETE_REAL" and i.get(s) is not None] for s in scores}
    neg = {s: [i[s] for i in rows if i["label"] == "DROP_LAST1" and i.get(s) is not None] for s in scores}
    out = []
    for s in scores:
        a = auc(pos[s], neg[s])
        if s == "expected_missing" and a is not None:
            a = 1 - a  # lower = more complete
        out.append(f"{s}={a:.3f}" if a is not None else f"{s}=n/a")
    print(f"{bname} (n_pos={len(pos['p_complete'])}, n_neg={len(neg['p_complete'])}): " + " ".join(out))
print("DONE")
