#!/usr/bin/env python3
"""Actual GPU time of the K2 (kab1c) chain, read-only, same definitions as regression/cumulative/costs.py:
training loop s = last progress.jsonl elapsed_s; job wall s = provenance started_at -> finished_at (the GPU is held by
the job the whole time); evaluation pure generation s = sum of per-record elapsed_s. Also the h / ħ probe cells of the
K2 evaluation (validated pooled cells) next to K1's, and the full-gate verdicts (frozen rule).
usage: k2_costs.py RUN_DIR   (writes RUN_DIR/results.json and regression/kab_twin/k2_costs.{json,txt})"""
import datetime as dt, glob, json, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"; RUNS = Path.home() / "upb-remote-evacuation-20261129/worker-runtime/dgx2/runs"
RD = Path(sys.argv[1]); ts = lambda s: dt.datetime.fromisoformat(s)


def latest(prefix):
    c = sorted(glob.glob(str(RUNS / f"{prefix}-2*")))
    return Path(c[-1]) if c else None


def prov(d):
    try:
        return json.load(open(d / "provenance.json"))
    except Exception:
        return {}


def wall(p):
    return round((ts(p["finished_at"]) - ts(p["started_at"])).total_seconds(), 1) if p.get("finished_at") and p.get("started_at") else None


out = {"schema": "k2-costs/1", "runs": {}}
for jid in ("K2-kab1c-lora", "K2-kab1c-eval", "GK3-kab1c-gate", "AGK3-kab1c-c4000-fullgate"):
    d = latest(jid)
    if d is None:
        out["runs"][jid] = None; continue
    p = prov(d); r = {"run_dir": str(d), "wall_s": wall(p), "status": p.get("status")}
    if jid.endswith("lora"):
        try:
            rows = [json.loads(l) for l in open(d / "train/progress.jsonl")]
            tr = [x for x in rows if x.get("kind") == "train"]
            r.update(loop_s=tr[-1].get("elapsed_s"), steps=tr[-1].get("step"))
        except Exception as e:
            r["loop_error"] = str(e)
    if jid.endswith("eval"):
        try:
            res = json.load(open(d / "gen/results.json"))
            r["generation_s"] = round(sum(x.get("elapsed_s", 0) for x in res["records"]), 1); r["records"] = len(res["records"])
        except Exception as e:
            r["generation_error"] = str(e)
    out["runs"][jid] = r
gpu = [v.get("wall_s") or 0 for k, v in out["runs"].items() if v and k in ("K2-kab1c-lora", "K2-kab1c-eval")]
out["gpu_wall_s_total"] = round(sum(gpu), 1)
ev = latest("K2-kab1c-eval")
cells = {}
for name, f in (("K2", S / f"regression/night/probes_{ev.name}.json" if ev else None),
                ("K1_eval1", S / "regression/night/probes_K1-kab1b-eval-1-20261204T005830Z.json")):
    if f is None or not f.exists():
        cells[name] = "missing"; continue
    c = json.load(open(f))["cells"]
    cells[name] = {k: [v["n_items"], v.get("rate_judged_marked"), v.get("ci95")] for k, v in c.items()
                   if v["pair"] in ("ħ|h", "ħ|χ", "ʕ|ħ", "q|k", "zˤ|z", "sˤ|s", "ðˤ|ð") and v["novelty"] == "all"
                   and v["calibration"] == "validated"}
out["probe_cells_validated"] = cells
for g in ("AGK3-kab1c-c4000-fullgate",):
    d = latest(g)
    try:
        out[g] = json.load(open(d / "results.json")).get("status") if d else None
    except Exception:
        out[g] = None
json.dump(out, open(S / "regression/kab_twin/k2_costs.json", "w"), ensure_ascii=False, indent=1)
lines = [f"{k}: {v}" for k, v in out["runs"].items()] + [f"GPU wall s (train + eval jobs): {out['gpu_wall_s_total']}"]
for name, c in cells.items():
    if isinstance(c, dict):
        lines += [f"  {name} {k}: {v}" for k, v in sorted(c.items()) if "|h|h|*|" in k or "|ħ|h|ħ|*|" in k]
open(S / "regression/kab_twin/k2_costs.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
json.dump({"status": "COMPLETE", **{k: out[k] for k in ("gpu_wall_s_total", "runs")}}, open(RD / "results.json", "w"), indent=1)
