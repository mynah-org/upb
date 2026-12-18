#!/usr/bin/env python3
"""Item 5 reproduction (pure, local): eos_repair pooled-validation discrepancy.

Reproduces Neon #10 Q3/Q5.3 from reviews/20261217_eospipe2/validate.json:
  pooled n_unique_judged=26, premature 1/26=0.0385, hard_fail_reasons=[]
  while pv11=23 (4 prem), de11=29 (4 prem), pv29=26 (1 prem), and the same
  receipt's coverage section says n_pooled_unique_judged_replay=58 with
  8 premature unique clusters (duration buckets 7+0+1; languages de4+it3+yo1).
Root-cause isolation: feed evaluate_validate three synthetic regimes with the
same statuses (proven-harm FAIL, coverage INCONCLUSIVE) and show the pooled
block only ever sees the INCONCLUSIVE one. No repo code is modified.
Run: python3 eos_audit.py   (imports experiments/prosody/eos_repair.py core)
"""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "prosody"))
import eos_repair as er  # noqa: E402


def vitems(n, served, refit, start=0, lang="en"):
    out = []
    for i in range(n):
        out.append({"id": f"{lang}|f{start+i}|11", "language": lang, "filename": f"f{start+i}",
                    "duration_s": 5.0,
                    "served": served(i) if callable(served) else served,
                    "refit": refit(i) if callable(refit) else refit,
                    "bias": None})
    return out


def vregime(items, kind="caps"):
    return {"pathology_kind": kind, "labelled_share_covered": 0.9,
            "labelled_share_raw": 0.9, "items": items, "screen": {}}


def main():
    v = json.load(open(ROOT / "reviews/20261217_eospipe2/validate.json"))
    g = v["gates"]
    print("=== validate.json as recorded ===")
    print("verdict:", g["verdict"])
    for name, r in sorted(g["regimes"].items()):
        print(f"  {name}: status={r['status']} n={r['n_unique_judged']} refit_prem={r['refit']['premature']} "
              f"cp_lo={r['premature_cp_lower']} dgood={r['delta_good']} p_gain={r['paired_good']['mcnemar_p_gain']}")
    p = g["pooled"]
    print(f"  POOL: n={p['n_unique_judged']} prem={p['refit_counts']['premature']} rate={p['premature_rate']} "
          f"hard={p['hard_fail_reasons']} incon={p['inconclusive_reasons']}")
    print(f"  coverage.n_pooled_unique_judged_replay = {v['coverage']['n_pooled_unique_judged_replay']}")
    print(f"  coverage premature by language: " +
          ", ".join(f"{l}:{i['premature_count']}" for l, i in sorted(v["coverage"]["languages"].items())
                    if i["premature_count"]))
    tot_prem_regimes = sum(g["regimes"][r]["refit"]["premature"] for r in g["regimes"])
    print(f"  sum of per-regime refit premature = {tot_prem_regimes} (pv11/pv29 share clusters)")
    print(f"  correct pooled (coverage basis): 8/58 = {8/58:.4f}, "
          f"CP-upper={er.cp_upper(8, 58)}, CP-lower={er.cp_lower(8, 58)}")
    print(f"  recorded pooled: 1/26 = {1/26:.4f}, CP-upper={er.cp_upper(1, 26)} (exact pv29 values)")

    print("\n=== synthetic reproduction through evaluate_validate ===")
    # pv11-like: n=23 (<30 coverage) with proven harm: 4 new premature, big good gain
    pv11 = vitems(23, "late", lambda i: "early" if i < 4 else "good", start=0)
    # pv29-like: n=26 coverage-inconclusive, 1 premature, significant gain
    pv29 = vitems(26, "late", lambda i: "early" if i == 0 else "good", start=100)
    # de11-like: n=29, 4 new premature (proven harm), gain not significant
    de11 = vitems(29, "late", lambda i: "early" if i < 4 else "good", start=200)
    out = er.evaluate_validate({"pv11": vregime(pv11), "pv29": vregime(pv29), "de11": vregime(de11)})
    for name, r in sorted(out["regimes"].items()):
        print(f"  {name}: status={r['status']} n={r['n_unique_judged']} prem={r['refit']['premature']} "
              f"p_gain={r['paired_good']['mcnemar_p_gain']}")
    pp = out["pooled"]
    print(f"  POOL: n_unique_judged={pp['n_unique_judged']} n_seed_items={pp['n_seed_items']} "
          f"prem={pp['refit_counts']['premature']} rate={pp['premature_rate']}")
    print(f"  pooled hard_fail={pp['hard_fail_reasons']}")
    print(f"  pooled inconclusive={pp['inconclusive_reasons']}")
    print(f"  any_pathological_significant_gain={pp['any_pathological_significant_gain']}")
    print(f"  verdict={out['verdict']}  (FAIL here only via regime proven harm)")
    assert pp["n_unique_judged"] == 26 and pp["refit_counts"]["premature"] == 1, \
        "synthetic pooled unexpectedly includes FAIL regimes"
    print("\nREPRODUCED: pooled block sees only the INCONCLUSIVE regime (pv29-like, n=26, prem=1);")
    print("FAIL regimes pv11/de11 contribute 0 items. Source: eos_repair.py:1197-1198")


if __name__ == "__main__":
    main()
