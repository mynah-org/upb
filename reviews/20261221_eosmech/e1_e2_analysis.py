#!/usr/bin/env python3
"""E1+E2 EOS mechanism discrimination (Neon #19): duration-bucket
premature rates (E1) and EOS-logit trajectory shape (E2), CPU on
existing dumps. Reuses eos_replay.classify/replay verbatim.
Arms: PAR/A1/A2/B3 from reviews/20261220_eos_cpu/data; R1/D3A*/
D3B3000 relayed here. Output: e1e2_results.json + stdout summary.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiments" / "r9" / "next"))
from eos_replay import FPS, classify, replay  # noqa: E402

EOS_CPU = HERE.parent / "20261220_eos_cpu" / "data"
ARMS = {
    "PAR": EOS_CPU / "PAR", "A1": EOS_CPU / "A1", "A2": EOS_CPU / "A2",
    "B3b": EOS_CPU / "B3",
    "R1": HERE / "R1", "D3A1000": HERE / "D3A1000", "D3A2000": HERE / "D3A2000",
    "D3A3000": HERE / "D3A3000", "D3B3000": HERE / "D3B3000",
}
THRESHOLD = -1.0  # diagnose receipt convention (Neon #19 E1 alignment)


def load_arm(name):
    base = ARMS[name]
    if (base / "pt11_traces.jsonl").exists():
        traces = {json.loads(l)["filename"]: json.loads(l)
                  for l in open(base / "pt11_traces.jsonl")}
        items = {json.loads(l)["id"].split("|")[1]: json.loads(l)
                 for l in open(base / "items.jsonl")}
        man = {json.loads(l)["filename"]: json.loads(l)
               for l in open(base / "pt11_manifest.jsonl")}
    else:
        dump = next(base.glob("*/pt11"))
        traces = {json.loads(l)["filename"]: json.loads(l)
                  for l in open(dump / "eos_traces.jsonl")}
        items = {json.loads(l)["id"].split("|")[1]: json.loads(l)
                 for l in open(base / "items.jsonl")}
        man = {json.loads(l)["filename"]: json.loads(l)
               for l in open(dump / "eval_manifest.jsonl")}
    return traces, items, man


def classify_arm(name):
    traces, items, man = load_arm(name)
    out = {}
    for fn, it in items.items():
        if it.get("end_min") is None or fn not in traces:
            continue
        tr = traces[fn]
        r = replay(it, THRESHOLD, countdown=1, logits=tr["eos"]) \
            if "eos" in tr else None
        if r is None:
            continue
        cls = classify(r["frames"], r["fired"], it["end_min"], it["end_max"])
        dur = man.get(fn, {}).get("duration")
        out[fn] = {"cls": cls, "frames": r["frames"],
                   "t_stop_s": r["frames"] / FPS,
                   "ref_dur_s": dur if dur is not None else (it["end_min"] + it["end_max"]) / 2,
                   "end_min": it["end_min"]}
    return out, traces


EDGES = [0.0, 0.0, 0.0]  # set in main from PAR end_min terciles


def bucket(d):
    e1, e2 = EDGES[1], EDGES[2]
    return "T1_short" if d <= e1 else ("T2_mid" if d <= e2 else "T3_long")


def main():
    arms = {}
    traces_by_arm = {}
    for name in ARMS:
        arms[name], traces_by_arm[name] = classify_arm(name)
    par_durs = sorted(v["end_min"] for v in arms.get("PAR", {}).values())
    if len(par_durs) >= 9:
        EDGES[1] = par_durs[len(par_durs) // 3]
        EDGES[2] = par_durs[2 * len(par_durs) // 3]
    res = {"arms": {}, "e1_premature_by_bucket": {}, "e2_delta_logit": {}}
    for name, items in arms.items():
        judged = [v for v in items.values() if v["cls"] != "never"]
        prem = [v for v in items.values() if v["cls"] in ("early", "empty")]
        res["arms"][name] = {
            "n_judged": len(judged), "n_premature": len(prem),
            "premature_rate": len(prem) / len(judged) if judged else None}
        by_b = defaultdict(lambda: [0, 0])
        for v in items.values():
            if v["cls"] == "never":
                continue
            b = bucket(v["end_min"])
            by_b[b][1] += 1
            if v["cls"] in ("early", "empty"):
                by_b[b][0] += 1
        res["e1_premature_by_bucket"][name] = {
            b: ({"prem": p, "n": n, "rate": p / n if n else None})
            for b, (p, n) in sorted(by_b.items())}
    # E1 delta vs PAR per bucket
    if "PAR" in arms:
        for name in arms:
            if name == "PAR":
                continue
            res["e1_premature_by_bucket"][name]["delta_vs_PAR"] = {
                b: (res["e1_premature_by_bucket"][name].get(b, {}).get("rate") or 0)
                   - (res["e1_premature_by_bucket"]["PAR"].get(b, {}).get("rate") or 0)
                for b in ("T1_short", "T2_mid", "T3_long")}
        # item persistence PAR->each arm
        par_prem = {fn for fn, v in arms["PAR"].items() if v["cls"] in ("early", "empty")}
        res["persistence"] = {}
        for name in arms:
            if name == "PAR":
                continue
            prem = {fn for fn, v in arms[name].items() if v["cls"] in ("early", "empty")}
            common = prem & par_prem
            res["persistence"][name] = {
                "premature_items": len(prem),
                "also_premature_in_PARENT": len(common),
                "parent_premature_items": len(par_prem)}
    # E2: delta-logit ramp by elapsed time (premature-in-ckpt items vs PAR traces)
    par_traces = traces_by_arm.get("PAR", {})
    for name in ("D3A1000", "D3A3000", "D3B3000", "R1"):
        if name not in traces_by_arm:
            continue
        buckets = [(0, 2), (2, 4), (4, 6), (6, 10), (10, 30)]
        acc = {b: [] for b in buckets}
        acc_ctrl = {b: [] for b in buckets}
        jumps_prem, jumps_ctrl = [], []
        for fn, v in arms[name].items():
            if fn not in par_traces or fn not in traces_by_arm[name]:
                continue
            a = traces_by_arm[name][fn]["eos"]
            b0 = par_traces[fn]["eos"]
            prem = v["cls"] in ("early", "empty")
            tgt = acc if prem else acc_ctrl
            for t in range(min(len(a), len(b0))):
                ts = t / FPS
                for lo, hi in buckets:
                    if lo <= ts < hi:
                        tgt[(lo, hi)].append(a[t] - b0[t])
                        break
            seg = a[max(0, len(a) - 6):len(a)]
            if len(seg) >= 2:
                jump = max(seg[i + 1] - seg[i] for i in range(len(seg) - 1))
                (jumps_prem if prem else jumps_ctrl).append(jump)
        def mean(x):
            return sum(x) / len(x) if x else None
        res["e2_delta_logit"][name] = {
            "premature_items": {f"{lo}-{hi}s": mean(acc[(lo, hi)]) for lo, hi in buckets},
            "control_items": {f"{lo}-{hi}s": mean(acc_ctrl[(lo, hi)]) for lo, hi in buckets},
            "mean_max_jump_last6_premature": mean(jumps_prem),
            "mean_max_jump_last6_control": mean(jumps_ctrl),
            "n_premature": len(jumps_prem), "n_control": len(jumps_ctrl)}
    (HERE / "e1e2_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["arms"], indent=1))
    print(json.dumps(res["e1_premature_by_bucket"], indent=1)[:2400])
    print(json.dumps(res["e2_delta_logit"], indent=1)[:1600])


if __name__ == "__main__":
    main()
