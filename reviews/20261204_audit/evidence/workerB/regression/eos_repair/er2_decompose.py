#!/usr/bin/env python3
"""ER2 step 1 (CPU, existing outputs only): where do the ~7 % shorter replay outputs of KC t4000 / K2 k2c4000 come from?
usage: er2_decompose.py GEN_DIR STIT_DIR OUT.json MODEL [MODEL ...]   (reference = base; role eval_replay)
Per (item, seed) pair, model vs base: duration split into lead + active span + trail (STIT energy estimates; active
span = duration - lead - trail, includes internal pauses), recognised phones (hyp length) vs reference length, phones
per second of active span (recogniser rate), last-word / last-phone reached (hyp covers the reference tail: the last
reference phone appears among the last 3 hypothesis phones), EOS-relevant: trail share. Bootstrap over items (2000).
Reading (fixed before looking): TRUNCATION if the hyp/ref length ratio falls by >= .05 or tail-reached falls by >= .05
(lower CI bound > 0 for the drop) ; RATE if the active span shortens by >= 4 % with hyp/ref within +-.03 and the
phones-per-second rise; TRAIL if >= 50 % of the duration loss is trail + lead; else MIXED."""
import json, sys, collections, random, math
from pathlib import Path
import numpy as np
gen, st, out, models = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
res = json.load(open(gen / "results.json")); per = json.load(open(gen / "per.json"))
obs = collections.defaultdict(dict)
for l in open(st / "obs_audio.jsonl"):
    o = json.loads(l)
    if o["measure"] in ("duration_s", "lead_s_est", "trail_s_est", "active_s_est", "max_internal_pause_s_est") and o["item"].startswith("eval_replay/"):
        obs[(o["system"], o["item"])][o["measure"]] = o["value"]
P = {}
for x in per["items"]:
    m, role = x["condition"].split("@")
    if role == "eval_replay": P[(m, x["filename"], x["seed"])] = x
R = {(x["model"], x["filename"], x["seed"]): x for x in res["records"] if x["role"] == "eval_replay"}
def tail_ok(p):
    return bool(p["hyp"]) and p["ref"][-1] in p["hyp"][-3:]
def feats(m, f, s):
    r, p, o = R.get((m, f, s)), P.get((m, f, s)), obs.get((m, f"eval_replay/{f}#s{s}"), {})
    if not r or not p or "duration_s" not in o: return None
    d, lead, trail = o["duration_s"], o.get("lead_s_est") or 0.0, o.get("trail_s_est") or 0.0
    span = max(1e-3, d - lead - trail)
    return {"dur": d, "lead": lead, "trail": trail, "span": span, "active": o.get("active_s_est"), "maxpause": o.get("max_internal_pause_s_est"),
            "hyp_ref": len(p["hyp"]) / max(1, len(p["ref"])), "pps": len(p["hyp"]) / span, "tail": float(tail_ok(p)), "per": p["edits"] / max(1, len(p["ref"])),
            "nref": len(p["ref"]), "lang": r["language"]}
def boot(v, n=2000):
    rng = random.Random(1); v = list(v); m = float(np.mean(v))
    bs = sorted(float(np.mean([v[rng.randrange(len(v))] for _ in v])) for _ in range(n)); return [round(m, 4), round(bs[int(.025 * n)], 4), round(bs[int(.975 * n)], 4)]
report = {"rule": __doc__, "models": {}}
for m in models:
    rows = []
    for (mm, f, s) in R:
        if mm != m: continue
        a, b = feats(m, f, s), feats("base", f, s)
        if a and b: rows.append((f, s, a, b))
    # item-level means of paired differences (seeds averaged per item)
    by = collections.defaultdict(list)
    for f, s, a, b in rows: by[f].append((a, b))
    def item_mean(fn): return [float(np.mean([fn(a, b) for a, b in v])) for v in by.values()]
    rep = {"n_pairs": len(rows), "n_items": len(by),
           "dur_rel": boot(item_mean(lambda a, b: a["dur"] / b["dur"] - 1)),
           "d_lead_s": boot(item_mean(lambda a, b: a["lead"] - b["lead"])), "d_trail_s": boot(item_mean(lambda a, b: a["trail"] - b["trail"])),
           "d_span_s": boot(item_mean(lambda a, b: a["span"] - b["span"])), "span_rel": boot(item_mean(lambda a, b: a["span"] / b["span"] - 1)),
           "d_dur_s": boot(item_mean(lambda a, b: a["dur"] - b["dur"])),
           "d_hyp_ref": boot(item_mean(lambda a, b: a["hyp_ref"] - b["hyp_ref"])), "pps_rel": boot(item_mean(lambda a, b: a["pps"] / max(1e-6, b["pps"]) - 1)),
           "d_tail_reached": boot(item_mean(lambda a, b: a["tail"] - b["tail"])), "d_per": boot(item_mean(lambda a, b: a["per"] - b["per"])),
           "d_maxpause_s": boot(item_mean(lambda a, b: (a["maxpause"] or 0) - (b["maxpause"] or 0))),
           "base_level": {k: round(float(np.mean([b[k] for _, _, _, b in rows])), 3) for k in ("dur", "lead", "trail", "span", "hyp_ref", "pps", "tail")}}
    dl = rep["d_dur_s"][0]; share_edges = (rep["d_lead_s"][0] + rep["d_trail_s"][0]) / dl if dl < 0 else None
    rep["share_of_loss_in_lead_trail"] = None if share_edges is None else round(share_edges, 3)
    trunc = (rep["d_hyp_ref"][0] <= -0.05 and rep["d_hyp_ref"][2] < 0) or (rep["d_tail_reached"][0] <= -0.05 and rep["d_tail_reached"][2] < 0)
    rate = rep["span_rel"][0] <= -0.04 and abs(rep["d_hyp_ref"][0]) <= 0.03 and rep["pps_rel"][1] > 0
    trail = share_edges is not None and share_edges >= 0.5
    rep["verdict"] = "TRUNCATION" if trunc else "TRAIL" if trail else "RATE" if rate else "MIXED"
    # per language and per length tercile (descriptive)
    L = collections.defaultdict(list); T = collections.defaultdict(list)
    q = np.quantile([b["nref"] for _, _, _, b in rows], [1 / 3, 2 / 3])
    for f, s, a, b in rows:
        L[a["lang"]].append((a, b)); T["short" if b["nref"] <= q[0] else "mid" if b["nref"] <= q[1] else "long"].append((a, b))
    def summ(v): return {"n": len(v), "dur_rel": round(float(np.mean([a["dur"] / b["dur"] - 1 for a, b in v])), 3),
                         "span_rel": round(float(np.mean([a["span"] / b["span"] - 1 for a, b in v])), 3),
                         "d_trail": round(float(np.mean([a["trail"] - b["trail"] for a, b in v])), 3),
                         "d_hyp_ref": round(float(np.mean([a["hyp_ref"] - b["hyp_ref"] for a, b in v])), 3),
                         "pps_rel": round(float(np.mean([a["pps"] / max(1e-6, b["pps"]) - 1 for a, b in v])), 3),
                         "d_tail": round(float(np.mean([a["tail"] - b["tail"] for a, b in v])), 3)}
    rep["by_language"] = {k: summ(v) for k, v in sorted(L.items())}; rep["by_length"] = {k: summ(v) for k, v in T.items()}
    report["models"][m] = rep
    print(f"== {m}: {rep['verdict']}  n_items {rep['n_items']}")
    for k in ("dur_rel", "d_dur_s", "d_lead_s", "d_trail_s", "d_span_s", "span_rel", "d_hyp_ref", "pps_rel", "d_tail_reached", "d_per", "d_maxpause_s"):
        print(f"   {k:16s} {rep[k]}")
    print("   share of loss in lead+trail", rep["share_of_loss_in_lead_trail"], " base", rep["base_level"])
    for k, v in rep["by_length"].items(): print("   len", k, v)
    for k, v in rep["by_language"].items(): print("   lang", k, v)
json.dump(report, open(out, "w"), indent=1)
