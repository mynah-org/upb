# CUM3 COPY of regression/cumulative2/costs2.py (untouched): ids / dirs renamed to CUM3 / run/cum_tk3; costs add the per-arm EOS dump stage.
"""CUM3 / KC COPY of regression/cumulative/costs.py (original untouched): adds the runs K2-kab1c*, KC-* (contrastive
branch) and CUM3-* (plans in run/cum_tk3), all December run dirs, and a per-arm GPU-second table for CUM2
(train + eval job walls; readout jobs are CPU and listed separately).
----- original docstring -----
Acquisition cost table (CPU, read-only): every Tamil / Kabyle backbone-acquisition training and evaluation run on worker B
(run dirs B3*, B3s2*, B8*, B9*, B11*, K1-kab1b*, CUM-*): arm, steps, GPU seconds, audio fed, acquisition level per
checkpoint (validated probe cells only).
  training GPU s  = last progress.jsonl "elapsed_s" (training loop only; caching / dry-run preflight excluded) and the
                    job wall time from provenance (started_at -> finished_at; the GPU is held by the job the whole time)
  evaluation GPU s = job wall time (generation + recogniser scoring) and the sum of per-record generation elapsed_s
  audio fed (h)   = steps x [n_target x mean target-pool duration + (batch - n_target) x mean replay-pool duration] / 3600,
                    from the manifest "duration" of the rows the trainer cached (pools = plan roles; rows the trainer
                    dropped are not subtracted); unique target hours = sum of target-pool durations
  acquisition     = probe rate judged as the marked member (Tamil rate_above_half; Kabyle rate_judged_marked) for the
                    checkpoint's model name in each evaluation that contains it; Tamil cells "<model>|<sym>|all",
                    Kabyle validated pooled cells (ðˤ: validated medial / final cells)
usage: costs.py OUT_PREFIX"""
import datetime as dt, glob, json, os, re, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"; RUNS = Path.home() / "upb-remote-evacuation-20261129/worker-runtime/dgx2/runs"
OUT = sys.argv[1]
PFX = ("B3-ta2", "B3s2-ta2", "B8-ta2", "B9-ta3", "B11-ta3", "K1-kab1b", "CUM-", "K2-kab1c", "KC-", "CUM2-", "CUM3-", "PX-", "TAE")
ts = lambda s: dt.datetime.fromisoformat(s)

def prov(d):
    try: return json.load(open(Path(d) / "provenance.json"))
    except Exception: return {}

def wall(p):
    return round((ts(p["finished_at"]) - ts(p["started_at"])).total_seconds(), 1) if p.get("finished_at") and p.get("started_at") else None

_man = {}
def durations(man):
    if man not in _man:
        _man[man] = {json.loads(l)["filename"]: float(json.loads(l).get("duration") or 0) for l in open(man)}
    return _man[man]

def nl_of(cmd, run_id):
    if run_id.startswith("CUM3-"):
        arm = re.search(r"(seqR|seqN|joint)", run_id); return S / "run/cum_tk3" / arm.group(1) if arm else None
    if run_id.startswith("CUM-"):
        arm = re.search(r"(seqR|seqN|joint)", run_id); return S / "run/cum_tk" / arm.group(1) if arm else None
    m = re.search(r"NL=(\S+)", cmd); return Path(m.group(1)) if m else None

train, evals = [], []
for d in sorted(glob.glob(str(RUNS / "*-202612*T*"))):
    rid = os.path.basename(d)
    if not rid.startswith(PFX): continue
    p = prov(d); cmd = p.get("command", "")
    tdir = Path(d) / "train"
    if (tdir / "progress.jsonl").exists():
        rows = [json.loads(l) for l in open(tdir / "progress.jsonl")]
        st = [r for r in rows if r.get("kind") == "start"]; tr = [r for r in rows if r.get("kind") == "train"]
        if not st or not tr: continue
        s0 = st[-1]; nl = nl_of(cmd, rid); fed = uniq = None
        try:
            plan = json.load(open(nl / "plan.json")); dur = durations(nl / "train.jsonl")
            tp = plan["roles"]["train_target"] + plan["roles"]["train_twin"]; rp = plan["roles"]["train_replay"]
            mt = sum(dur.get(x["filename"], 0) for x in tp) / max(1, len(tp)); mr = sum(dur.get(x["filename"], 0) for x in rp) / max(1, len(rp))
            B = s0["batch_size"]; nt = 0 if s0["arm"] == "replay_only" else max(1, round(B * s0["target_share"]))
            steps_run = tr[-1]["step"] - s0["step"]
            fed = round(steps_run * (nt * mt + (B - nt) * mr) / 3600, 2)
            uniq = round(sum(dur.get(x["filename"], 0) for x in {x["filename"]: x for x in tp}.values()) / 3600, 2) if nt else 0.0
        except Exception as e:
            fed = f"n/a ({type(e).__name__})"
        train.append({"run": rid, "arm": s0["arm"], "plan_dir": str(nl), "start_step": s0["step"], "final_step": tr[-1]["step"],
                      "train_loop_s": round(tr[-1]["elapsed_s"], 1), "job_wall_s": wall(p),
                      "audio_fed_h": fed, "unique_target_h": uniq, "rows": s0.get("rows"), "lora": bool(s0.get("lora")), "table": s0.get("train_table"),
                      "status": p.get("status")})
    elif (Path(d) / "gen/results.json").exists():
        res = json.load(open(Path(d) / "gen/results.json"))
        gen_s = round(sum(r.get("elapsed_s", 0) for r in res["records"]), 1)
        evals.append({"run": rid, "models": list(res.get("models", {})), "records": len(res["records"]), "job_wall_s": wall(p),
                      "generation_s": gen_s, "deltas": {k: (v.get("path") if v else None) for k, v in res.get("models", {}).items()}})

# acquisition level per checkpoint, from the probe files of each evaluation
TA = ["ɻ", "ɖ", "ʈ", "ɭ", "ɳ"]
KAB = [("ħ|h", "ħ", "*"), ("ħ|χ", "ħ", "*"), ("ʕ|ħ", "ʕ", "*"), ("q|k", "q", "*"), ("zˤ|z", "zˤ", "*"), ("sˤ|s", "sˤ", "*"), ("ðˤ|ð", "ðˤ", "medial"), ("ðˤ|ð", "ðˤ", "final")]
PROBES = {}
for f in sorted(glob.glob(str(S / "regression/ta_acq/*.json"))) + sorted(glob.glob(str(S / "regression/night/probes_*.json"))):
    try:
        r = json.load(open(f)).get("results", "")
    except Exception:
        continue
    m = re.search(r"runs/([^/]+)/gen/results.json", str(r))
    if m and "disjoint" not in f: PROBES[m.group(1)] = f  # text-disjoint subsets are not the full evaluation
def probe_file(rid):
    return PROBES.get(rid)
levels = []
for e in evals:
    f = probe_file(e["run"])
    if not f: e["probes"] = "absent"; continue
    pr = json.load(open(f)); e["probes"] = str(f)
    for m, path in e["deltas"].items():
        ck = None
        if path:
            mm = re.search(r"runs/([^/]+)/train/delta_(\d+)", path); ck = f"{mm.group(1)}:{int(mm.group(2))}" if mm else path
        row = {"evaluation": e["run"], "model": m, "checkpoint": ck or "Mixed23 (base)"}
        if pr.get("schema") == "upb-ssl-probe-score/1":
            for s in TA:
                c = pr["cells"].get(f"{m}|{s}|all"); row[s] = c and c["rate_above_half"]
            for s in TA:
                c = pr["cells"].get(f"real_speech|{s}|all"); row.setdefault("real_speech", {})[s] = c and c["rate_above_half"]
        else:
            for pair, ph, pos in KAB:
                c = pr["cells"].get(f"{m}|{pair}|{ph}|{pos}|all")
                row[f"{ph}({pair},{pos})"] = c["rate_judged_marked"] if c and c.get("calibration") == "validated" else None
        levels.append(row)
per_arm = {}
for d in sorted(glob.glob(str(RUNS / "CUM3-*-202612*T*"))):
    rid = os.path.basename(d); m = re.match(r"CUM3-(seqR|seqN|joint)-(train|eosdump|eosfit|eval|readout)-", rid)
    if not m: continue
    p = prov(d); a = per_arm.setdefault(m.group(1), {})
    a[m.group(2) + "_wall_s"] = wall(p); a[m.group(2) + "_run"] = rid; a[m.group(2) + "_status"] = p.get("status")
    if m.group(2) == "train" and (Path(d) / "train/progress.jsonl").exists():
        tr = [json.loads(l) for l in open(Path(d) / "train/progress.jsonl")]; tr = [r for r in tr if r.get("kind") == "train"]
        a["train_loop_s"] = round(tr[-1]["elapsed_s"], 1) if tr else None
    if m.group(2) == "eval" and (Path(d) / "gen/results.json").exists():
        a["generation_s"] = round(sum(r.get("elapsed_s", 0) for r in json.load(open(Path(d) / "gen/results.json"))["records"]), 1)
for a in per_arm.values():
    a["gpu_wall_s"] = round(sum(a.get(k) or 0 for k in ("train_wall_s", "eosdump_wall_s", "eval_wall_s")), 1)
out = {"schema": "upb-acquisition-costs/1", "cum3_per_arm": per_arm, "cum3_gpu_wall_s": round(sum(a["gpu_wall_s"] for a in per_arm.values()), 1), "generated": dt.datetime.now().isoformat(timespec="seconds"), "rule": __doc__,
       "training": train, "evaluation": evals, "acquisition_levels": levels}
json.dump(out, open(OUT + ".json", "w"), ensure_ascii=False, indent=1)
L = ["ACQUISITION COSTS (worker B; GPU seconds = job wall unless stated; audio fed from manifest durations)", "",
     f"{'training run':<44} {'arm':<11} {'steps':>11} {'loop s':>8} {'wall s':>8} {'fed h':>7} {'uniq tgt h':>10}"]
for t in train:
    L.append(f"{t['run']:<44} {t['arm']:<11} {t['start_step']:>5}->{t['final_step']:<5} {t['train_loop_s']:>8} {str(t['job_wall_s']):>8} {str(t['audio_fed_h']):>7} {str(t['unique_target_h']):>10}")
L += ["", f"{'evaluation run':<44} {'records':>7} {'wall s':>8} {'gen s':>8}  models"]
for e in evals:
    L.append(f"{e['run']:<44} {e['records']:>7} {str(e['job_wall_s']):>8} {e['generation_s']:>8}  {' '.join(e['models'])}")
L += ["", "ACQUISITION LEVEL per checkpoint (probe rate judged marked; Tamil all cells; Kabyle validated cells)"]
for r in levels:
    L.append(f"{r['evaluation'][:34]:<34} {r['model']:<11} {r['checkpoint'][:40]:<40} " + " ".join(f"{k}={v if v is None else round(v, 2)}" for k, v in r.items() if k not in ("evaluation", "model", "checkpoint", "real_speech")))
L += ["", "CUM3 per arm (GPU s = train + eval job walls; readout = CPU)"] + [f"{k}: {v}" for k, v in per_arm.items()] + [f"CUM3 total GPU wall s: {out['cum3_gpu_wall_s']}"]
Path(OUT + ".txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
