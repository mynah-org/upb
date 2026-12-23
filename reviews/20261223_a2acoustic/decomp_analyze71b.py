"""Sec.71b Part A trigger evaluation from freerun_decomp71b outputs.

Locked trigger (SUPERVISED_TRACK sec.71b): architectural follow-up is
motivated only if >= 50% of pt early stops (< -0.1 s vs Tend_GT) show
genuine missing terminal phones (align == "omission"), OR >= 50% of pv
late stops (> +0.1 s) have silent tail > 0.6 s after complete
realisation (align == "complete"). Denominators exclude abstain /
no_speech rows (counted and reported). Descriptive medians alongside.
usage: decomp_analyze71b.py PT_JSON PV_JSON   (either may be "-")
"""
import json
import statistics
import sys
from collections import Counter


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def analyze(rows, panel):
    rows = [r for r in rows if r.get("fr_offset_frames") is not None]
    early = [r for r in rows if r["fr_offset_frames"] < -1.25]
    late = [r for r in rows if r["fr_offset_frames"] > 1.25]
    def frac(subset, pred):
        cls = [r for r in subset if r["align"] in ("complete", "omission")]
        hit = [r for r in cls if pred(r)]
        return {"n_subset": len(subset), "n_classified": len(cls),
                "n_hit": len(hit),
                "fraction": (len(hit) / len(cls)) if cls else None}
    out = {
        "panel": panel, "n": len(rows),
        "align_counts": dict(Counter(r["align"] for r in rows)),
        "fr_offset_frames_median": _med([r["fr_offset_frames"] for r in rows]),
        "tail_lag_s_median": _med([r.get("tail_lag_s") for r in rows]),
        "eff_speech_s_median": _med([r.get("eff_speech_s") for r in rows]),
        "tend_s_median": _med([r["tend_frames"] / 12.5 for r in rows]),
        "early_omission": frac(early, lambda r: r["align"] == "omission"),
        "late_longtail_complete": frac(
            late, lambda r: r["align"] == "complete"
            and r.get("tail_lag_s") is not None and r["tail_lag_s"] > 0.6),
    }
    return out


def main(argv):
    res = {}
    for panel, path in (("pt", argv[1]), ("pv", argv[2])):
        if path != "-":
            d = json.load(open(path))
            res[panel] = analyze(d["rows"], panel)
    trig = []
    if "pt" in res:
        f = res["pt"]["early_omission"]["fraction"]
        trig.append(("pt_early_omission>=0.50", f is not None and f >= 0.50, f))
    if "pv" in res:
        f = res["pv"]["late_longtail_complete"]["fraction"]
        trig.append(("pv_late_longtail>=0.50", f is not None and f >= 0.50, f))
    res["trigger_fired"] = bool(trig) and any(t[1] for t in trig)
    res["trigger_detail"] = trig
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
