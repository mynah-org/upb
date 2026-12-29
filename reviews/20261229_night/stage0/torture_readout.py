#!/usr/bin/env python3
"""Torture battery readout (TORTURE_SPEC v1): paired OFF (native) vs ON
(controller v1 defaults) over panel_torture.jsonl, seeds 11/29.
Estimator identical to ctrl94_readout.py (80 ms RMS hysteresis activity)
for CTRL94 comparability; STIT speech_bounds cross-check is separate.
usage (worker): torture_readout.py BASE OUT.json
  BASE=.../N28TORTURE with dirs off11/off29/on11/on29 (ev/wav + diag/ctrl_records.jsonl)
"""
import json, os, glob, sys
from collections import Counter, defaultdict
import numpy as np, soundfile as sf

base = sys.argv[1]; out_path = sys.argv[2]
MAN = "/home/gabriele/upb-runtime/staging-night28/panel_torture.jsonl"
lang_of = {}
for line in open(MAN):
    if line.strip():
        r = json.loads(line)
        lang_of[r["filename"]] = r.get("language") or r["filename"].split("__")[0]

def rms_frames(path):
    x, sr = sf.read(path)
    mono = x.mean(axis=1) if x.ndim > 1 else x
    hop = int(sr * 0.08); n = len(mono) // hop
    return np.array([np.sqrt(np.mean(mono[i*hop:(i+1)*hop]**2)) for i in range(n)])

def act_hyst(fr):
    if len(fr) == 0: return np.zeros(0, dtype=bool)
    p90 = np.percentile(fr, 90); act = np.zeros(len(fr), dtype=bool); st = bool(fr[0] > 0.12*p90)
    for i, v in enumerate(fr):
        if st and v < 0.05*p90: st = False
        elif not st and v > 0.12*p90: st = True
        act[i] = st
    return act

ctrl = {}
for seed in (11, 29):
    p = os.path.join(base, f"on{seed}", "diag", "ctrl_records.jsonl")
    if os.path.exists(p):
        for line in open(p):
            if line.strip():
                r = json.loads(line); ctrl[(r["item"], r["seed"])] = r

rows = []
for (fn, seed), r in sorted(ctrl.items()):
    offp = glob.glob(os.path.join(base, f"off{seed}", "ev", "wav", f"*{fn}*__s{seed}.wav"))
    onp = glob.glob(os.path.join(base, f"on{seed}", "ev", "wav", f"*{fn}*__s{seed}.wav"))
    if not offp or not onp:
        rows.append({"item": fn, "seed": seed, "status": "MISSING_WAV"}); continue
    fro = rms_frames(offp[0]); fron = rms_frames(onp[0])
    acto = act_hyst(fro); actn = act_hyst(fron)
    last_o = int(np.nonzero(acto)[0][-1]) if acto.any() else -1
    last_n = int(np.nonzero(actn)[0][-1]) if actn.any() else -1
    stop = r["stop_frame"]
    rows.append({"item": fn, "seed": seed, "lang": lang_of.get(fn, "?"),
                 "reason": r["reason"], "stop": stop,
                 "off_frames": len(fro), "on_frames": len(fron),
                 "served_trail_s": round(float(max(0.0, (len(fron)-1-last_n)*0.08)), 2),
                 "native_trail_s": round(float(max(0.0, (len(fro)-1-last_o)*0.08)), 2),
                 "cut_frames": int(acto[stop:].sum()) if stop < len(acto) else 0,
                 "cut": int(acto[stop:].sum()) >= 3 if stop < len(acto) else False})

meas = [r for r in rows if r.get("status") != "MISSING_WAV"]
def dist(rs, k):
    v = np.array([r[k] for r in rs], dtype=float)
    if len(v) == 0: return {}
    return {"n": len(v), "p50": round(float(np.percentile(v, 50)), 2),
            "p90": round(float(np.percentile(v, 90)), 2), "p95": round(float(np.percentile(v, 95)), 2),
            "p99": round(float(np.percentile(v, 99)), 2), "max": round(float(v.max()), 2),
            "gt1": round(float(np.mean(v > 1)), 4), "gt2": round(float(np.mean(v > 2)), 4),
            "gt5": round(float(np.mean(v > 5)), 4)}
by_lang = {}
for lg in sorted({r["lang"] for r in meas}):
    rs = [r for r in meas if r["lang"] == lg]
    by_lang[lg] = {"native": dist(rs, "native_trail_s"), "served": dist(rs, "served_trail_s"),
                   "cuts": [r["item"] for r in rs if r["cut"]]}
item_level = {}
seen = defaultdict(list)
for r in meas: seen[r["item"]].append(r)
item_level = {"n_items": len(seen),
              "any_seed_served_gt2": sum(1 for rs in seen.values() if any(r["served_trail_s"] > 2 for r in rs)),
              "rule_of_three_95_upper_if_zero": round(3.0/len(seen), 4) if seen else None}
summary = {"n": len(meas), "missing_wav": len(rows) - len(meas),
           "reasons": dict(Counter(r["reason"] for r in meas)),
           "native": dist(meas, "native_trail_s"), "served": dist(meas, "served_trail_s"),
           "cut_rate": round(float(np.mean([r["cut"] for r in meas])), 4) if meas else None,
           "cuts": [r for r in meas if r["cut"]],
           "item_level": item_level, "by_language": by_lang}
json.dump({"summary": summary, "rows": rows}, open(out_path, "w"), indent=1)
print(json.dumps({k: summary[k] for k in ("n", "missing_wav", "reasons", "native", "served", "cut_rate", "item_level")}, indent=1))
print("cuts:", [(c["item"][:28], c["seed"], c["cut_frames"]) for c in summary["cuts"]])
worst = max(by_lang.items(), key=lambda kv: kv[1]["served"].get("gt2", 0)) if by_lang else None
print("worst-language served gt2:", worst[0], worst[1]["served"].get("gt2"), "n=", worst[1]["served"].get("n"))
