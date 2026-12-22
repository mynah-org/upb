"""H1 sec.67 EOS readout (CPU, local): H1T01@1000 vs D3a@1000 EOS dumps.

Usage:
  h1_eos_readout.py <items.jsonl> <d3a_pv_dir> <h1_pv_dir> <d3a_pt_dir> <h1_pt_dir>
Dirs hold eos_traces.jsonl (+ eval_manifest.jsonl for durations).
Matched comparison: SAME items file (eosmech-era bounds, both arms) —
the clock bias cancels in paired deltas; absolute rates inherit the
eosmech convention (threshold -1.0, countdown 1, classify margins
early 0.1 s / late 0.6 s). Prints JSON + writes h1_eos_readout.json.

Endpoints (sec.67): PV late-stop (primary timing), PT premature-stop,
silent-tail distribution (stop_frame/FPS - Tend_mid, fired items),
caps (trace length >= 375), repetition proxy (generated/GT duration).
Decision per sec.67 rule. Retention duals and AR /q/ recall are NOT
computed here (separate probe chains; only needed if the EOS decision
is positive).
"""
import json
import math
import os
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "experiments", "r9", "next"))
import eos_replay as er  # noqa: E402

THR, COUNTDOWN = -1.0, 1
CAP_FRAMES = 375


def load_items(path):
    items = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            items[r["id"].split("|")[1]] = r
    return items


def load_traces(dump_dir):
    traces = {}
    with open(os.path.join(dump_dir, "eos_traces.jsonl")) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                traces[r["filename"]] = r
    man = {}
    mp = os.path.join(dump_dir, "eval_manifest.jsonl")
    if os.path.exists(mp):
        for line in open(mp):
            if line.strip():
                r = json.loads(line)
                man[r["filename"]] = r
    return traces, man


def classify_arm(traces, man, items):
    """filename -> record for judged items present in this arm."""
    out = {}
    for fn, tr in traces.items():
        it = items.get(fn)
        if it is None or it.get("end_min") is None or it.get("end_max") is None:
            continue
        logits = tr.get("eos") or []
        frames, fired, _ = er.stop_frame(logits, THR, countdown=COUNTDOWN)
        cls = er.classify(frames, fired, it["end_min"], it["end_max"])
        tend_mid = 0.5 * (it["end_min"] + it["end_max"])
        gt_dur = (man.get(fn) or {}).get("duration")
        out[fn] = {"cls": cls, "fired": bool(fired),
                   "stop_frame": int(frames) if fired else None,
                   "n_frames": len(logits),
                   "silent_tail_s": (frames / er.FPS - tend_mid) if fired else None,
                   "dur_ratio": (len(logits) / er.FPS / float(gt_dur))
                   if gt_dur else None}
    return out


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _bootstrap_ci_mean_diff(diffs, seed=20261222, n_boot=4000):
    """Percentile bootstrap CI95 for the mean of paired diffs."""
    import random
    diffs = list(diffs)
    if not diffs:
        return None
    rng = random.Random(seed)
    n = len(diffs)
    boots = []
    for _ in range(n_boot):
        boots.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    boots.sort()
    return [boots[int(0.025 * (n_boot - 1))], boots[int(0.975 * (n_boot - 1))]]


def decide(pv_late_delta, pv_late_ci, pt_prem_delta):
    """Sec.67 decision rule on (PV late delta, its CI95, PT premature delta)."""
    if pv_late_delta is None or pv_late_ci is None or pt_prem_delta is None:
        return "INCONCLUSIVE", ["endpoints_unavailable"]
    reasons = []
    ci_excl0_neg = pv_late_ci[1] < 0
    if pv_late_delta <= -0.05 and ci_excl0_neg and pt_prem_delta <= 0.03:
        return "PROMOTE-CANDIDATE-3000", ["pv_late_improved_pt_premature_guarded"]
    if pv_late_delta <= -0.05 and ci_excl0_neg and pt_prem_delta >= 0.05:
        return "BIAS-TRADEOFF", ["pv_late_improved_pt_premature_worsened"]
    if abs(pv_late_delta) <= 0.03 and abs(pt_prem_delta) <= 0.03:
        return "ABANDON-H1-AS-TRAINING-FIX", ["both_deltas_within_0.03"]
    reasons.append("sec67_rule_no_branch")
    return "INCONCLUSIVE", reasons


def panel_report(d3a, h1, endpoint_cls):
    common = sorted(set(d3a) & set(h1))
    rows = [(fn, d3a[fn], h1[fn]) for fn in common]
    def rate(arm_idx, cls):
        if not rows:
            return None
        return sum(1 for _, a, b in rows if (a if arm_idx == 0 else b)["cls"] == cls) / len(rows)
    diffs = []
    for _, a, b in rows:
        diffs.append((1.0 if b["cls"] == endpoint_cls else 0.0)
                     - (1.0 if a["cls"] == endpoint_cls else 0.0))
    delta = (sum(diffs) / len(diffs)) if diffs else None
    return {
        "n_common_judged": len(rows),
        "d3a_cls": dict(Counter(a["cls"] for _, a, _ in rows)),
        "h1_cls": dict(Counter(b["cls"] for _, _, b in rows)),
        "endpoint_cls": endpoint_cls,
        "d3a_rate": rate(0, endpoint_cls), "h1_rate": rate(1, endpoint_cls),
        "paired_delta": delta,
        "paired_delta_ci95": _bootstrap_ci_mean_diff(diffs),
        "d3a_silent_tail_median_s": _median([a["silent_tail_s"] for _, a, _ in rows]),
        "h1_silent_tail_median_s": _median([b["silent_tail_s"] for _, _, b in rows]),
        "d3a_caps": sum(1 for _, a, _ in rows if a["n_frames"] >= CAP_FRAMES),
        "h1_caps": sum(1 for _, _, b in rows if b["n_frames"] >= CAP_FRAMES),
        "d3a_dur_ratio_median": _median([a["dur_ratio"] for _, a, _ in rows]),
        "h1_dur_ratio_median": _median([b["dur_ratio"] for _, _, b in rows]),
    }


def main(argv):
    items = load_items(argv[1])
    panels = {}
    for panel, (d3a_dir, h1_dir, cls) in {
            "pv": (argv[2], argv[3], "late"),
            "pt": (argv[4], argv[5], "early")}.items():
        d3a, d3a_man = load_traces(d3a_dir)
        h1, h1_man = load_traces(h1_dir)
        panels[panel] = panel_report(classify_arm(d3a, d3a_man, items),
                                     classify_arm(h1, h1_man, items), cls)
    verdict, reasons = decide(panels["pv"]["paired_delta"],
                              panels["pv"]["paired_delta_ci95"],
                              panels["pt"]["paired_delta"])
    out = {"panels": panels, "verdict": verdict, "reasons": reasons,
           "conventions": {"threshold": THR, "countdown": COUNTDOWN,
                           "items": argv[1], "fps": er.FPS}}
    with open("h1_eos_readout.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
