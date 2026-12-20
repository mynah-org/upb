#!/usr/bin/env python3
"""Neon #15 Q2/Q3 EOS CPU analyses on existing dumps (0 GPU-h).

Reuses experiments/r9/next/eos_replay.stop_frame/classify verbatim.
Validates shift=0 counts against the §59 diagnose receipts before any
sweep/transition output is trusted. Data: reviews/20261220_eos_cpu/data/
(copied 2026-12-20 from dgx/dgx2 staging-step4 items + EOSDUMP-S59 traces).
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "r9" / "next"))
from eos_replay import classify, replay  # noqa: E402

DATA = Path(__file__).parent / "data"
ARMS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["PAR", "A1", "A2"]
THRESHOLD, COUNTDOWN = -1.0, 1


def load_arm(arm):
    items = [json.loads(l) for l in open(DATA / arm / "items.jsonl")]
    traces = {}
    for regime in ("pv11", "pt11"):
        for l in open(DATA / arm / f"{regime}_traces.jsonl"):
            t = json.loads(l)
            traces[f"{t['condition']}|{t['filename']}|{t['seed']}"] = t["eos"]
    joined = []
    for it in items:
        if it.get("reject"):
            continue
        lg = traces.get(it["id"])
        if lg is None:
            continue
        joined.append({**it, "logits": lg})
    return joined


def class_of(it, shift=0.0):
    r = replay(it, THRESHOLD, COUNTDOWN, shift)
    if r["status"] != "ok":
        return r["status"]  # censored / ambiguous
    return classify(r["frames"], r["fired"], it["end_min"], it["end_max"])


def rates(rows, shift=0.0):
    c = collections.Counter(class_of(r, shift) for r in rows)
    judged = sum(c[k] for k in ("early", "empty", "good", "late", "never"))
    def rate(*ks):
        return round(sum(c[k] for k in ks) / judged, 4) if judged else None
    return {"n": judged, "counts": dict(c), "late_rate": rate("late"),
            "never_rate": rate("never"), "premature_rate": rate("early", "empty"),
            "early_rate": rate("early"), "good_rate": rate("good")}


def main():
    arms = {a: load_arm(a) for a in ARMS}
    out = {}
    print("== validation / shift=0 rates (fit split; all-split in JSON) ==")
    for a, rows in arms.items():
        pv = [r for r in rows if r["language"] != "pt" and r.get("split") == "fit"]
        pt = [r for r in rows if r["language"] == "pt" and r.get("split") == "fit"]
        out[a] = {"pv_fit": rates(pv), "pt_fit": rates(pt),
                  "pv_all": rates([r for r in rows if r["language"] != "pt"]),
                  "pt_all": rates([r for r in rows if r["language"] == "pt"])}
        print(a, "PVfit", out[a]["pv_fit"]["counts"], "late", out[a]["pv_fit"]["late_rate"],
              "| PTfit", out[a]["pt_fit"]["counts"], "prem", out[a]["pt_fit"]["premature_rate"])

    print("\n== transition matrices (item class PAR -> child, valid in both) ==")
    by_id = {a: {r["id"]: r for r in rows} for a, rows in arms.items()}
    out["transitions"] = {}
    for child in [a for a in ARMS if a != "PAR"]:
        common = [i for i in by_id["PAR"] if i in by_id[child]]
        for grp, sel in (("PV", lambda r: r["language"] != "pt"),
                         ("PT", lambda r: r["language"] == "pt")):
            m = collections.Counter()
            for i in common:
                if not sel(by_id["PAR"][i]):
                    continue
                m[(class_of(by_id["PAR"][i]), class_of(by_id[child][i]))] += 1
            out["transitions"][f"PAR->{child}/{grp}"] = {f"{a}->{b}": n for (a, b), n in sorted(m.items())}
            print(f"PAR->{child}/{grp} (n={sum(m.values())}):", dict(sorted(m.items())))

    print("\n== joint bias Pareto sweep (ALL valid items; shift>0 = earlier stop) ==")
    shifts = [round(-4 + 0.25 * k, 2) for k in range(33)]
    out["sweep"] = {}
    for a, rows in arms.items():
        pv = [r for r in rows if r["language"] != "pt"]
        pt = [r for r in rows if r["language"] == "pt"]
        curve = []
        for s in shifts:
            rp, rt = rates(pv, s), rates(pt, s)
            curve.append({"shift": s, "pv_late": rp["late_rate"], "pv_never": rp["never_rate"],
                          "pv_premature": rp["premature_rate"], "pt_premature": rt["premature_rate"],
                          "pt_early": rt["early_rate"], "pt_late": rt["late_rate"]})
        out["sweep"][a] = curve
        hit = next((c for c in curve if c["pv_late"] is not None and c["pv_late"] <= 0.02), None)
        best = min(curve, key=lambda c: (c["pv_late"] or 9) + (c["pt_premature"] or 9))
        print(a, "first PVlate<=2%:", hit, "| min(pv_late+pt_prem):", best)

    json.dump(out, open(Path(__file__).parent / "eos_cpu_results.json", "w"), indent=1)
    print("\nsaved eos_cpu_results.json")


if __name__ == "__main__":
    main()
