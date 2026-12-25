"""EOS-invariance proxy scan over EXISTING evaluator artifacts (CPU, 0 GPU-h).

For each artifact dir: reads results.json records (upb_true_cfg2 condition),
computes duration-ratio proxy bands (premature <0.8, late >1.25, gross
<0.5/>1.6, cap = hit_max_frames) per language with Wilson 95% intervals, and
records panel identity (checkpoint_step, arm, seeds, n, languages).
Duration ratio denominators include reference silence: proxies, NOT content
verdicts (see ANALYSIS_existing.md section 1). Cross-artifact comparison is
valid only where panel/seed/prompt contracts match; the receipt records
enough identity to judge that.

usage: eosinv_scan.py ARTIFACT_DIR... --out OUT.json
"""
import json
import math
import os
import sys


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def bands(recs):
    n = len(recs)
    def cnt(pred):
        return sum(1 for r in recs if pred(r))
    ratios = sorted(r["duration_ratio"] for r in recs
                    if isinstance(r.get("duration_ratio"), (int, float)))
    med = ratios[n // 2] if ratios else None
    return {
        "n": n,
        "median_ratio": med,
        "premature_lt0.8": [cnt(lambda r: r.get("duration_ratio", 9) < 0.8),
                            wilson(cnt(lambda r: r.get("duration_ratio", 9) < 0.8), n)],
        "late_gt1.25": [cnt(lambda r: r.get("duration_ratio", 0) > 1.25),
                        wilson(cnt(lambda r: r.get("duration_ratio", 0) > 1.25), n)],
        "gross_short_lt0.5": cnt(lambda r: r.get("duration_ratio", 9) < 0.5),
        "gross_long_gt1.6": cnt(lambda r: r.get("duration_ratio", 0) > 1.6),
        "cap": [cnt(lambda r: bool(r.get("hit_max_frames"))),
                wilson(cnt(lambda r: bool(r.get("hit_max_frames"))), n)],
        "empty": cnt(lambda r: not r.get("frames")),
    }


def main():
    args = sys.argv[1:]
    out = args[args.index("--out") + 1]
    dirs = [a for a in args if a != "--out" and a != out]
    results = []
    for d in dirs:
        p = os.path.join(d, "results.json")
        if not os.path.exists(p):
            results.append({"dir": d, "status": "NO_RESULTS"})
            continue
        doc = json.load(open(p))
        recs = [r for r in doc.get("records", [])
                if r.get("condition") == "upb_true_cfg2"]
        by_lang = {}
        for r in recs:
            by_lang.setdefault(r.get("language"), []).append(r)
        results.append({
            "dir": d,
            "experiment": doc.get("experiment"),
            "arm": doc.get("arm"),
            "checkpoint_step": doc.get("checkpoint_step"),
            "seeds": sorted({r.get("seed") for r in recs}),
            "prompt_policies": sorted({str(r.get("prompt_policy")) for r in recs}),
            "all": bands(recs),
            "by_language": {k: bands(v) for k, v in sorted(by_lang.items())},
        })
        a = results[-1]["all"]
        print(f"{os.path.basename(d):45s} n={a['n']:4d} med={a['median_ratio']} "
              f"prem={a['premature_lt0.8'][0]} late={a['late_gt1.25'][0]} "
              f"cap={a['cap'][0]} empty={a['empty']}", flush=True)
    with open(out, "w") as fh:
        json.dump({"schema": "upb-eosinv-scan/1", "artifacts": results},
                  fh, indent=1)
    print("WROTE", out)


if __name__ == "__main__":
    main()
