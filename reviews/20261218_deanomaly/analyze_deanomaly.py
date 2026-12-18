#!/usr/bin/env python3
"""DE anomaly diagnostic: single-unit driver of SEQSTEP3TRIM2-S11 DE gated FAIL.

CPU-only, existing artifacts only. Run on dgx via ~/fable-upb-staging/cpu.sh
with PYTHONPATH=<stit>/src. Root = nc1 exp dir (arg1, default ~/upb-runtime/exp/nc1).
Outputs JSON (arg2, default ./deanomaly_out.json) + CSVs beside it.
"""
import json, sys, csv, math
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "upb-runtime/exp/nc1"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("deanomaly_out.json")
TARGET_FN = "de__5283_4428_000564"
rng_seed = 20261218

def load_rec(arm_dir):
    p = ROOT / arm_dir / f"{arm_dir}_preserve" / "recognition.json"
    if not p.exists():
        return None, p
    return json.loads(p.read_text()), p

def align_ops(ref, hyp):
    n, m = len(ref), len(hyp)
    D = [[0]*(m+1) for _ in range(n+1)]
    for i in range(1, n+1): D[i][0] = i
    for j in range(1, m+1): D[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            c = 0 if ref[i-1] == hyp[j-1] else 1
            D[i][j] = min(D[i-1][j-1]+c, D[i-1][j]+1, D[i][j-1]+1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i-1][j-1] + (0 if ref[i-1]==hyp[j-1] else 1):
            ops.append(("match" if ref[i-1]==hyp[j-1] else "sub", i-1, j-1)); i -= 1; j -= 1
        elif i > 0 and D[i][j] == D[i-1][j]+1:
            ops.append(("del", i-1, None)); i -= 1
        else:
            ops.append(("ins", None, j-1)); j -= 1
    return ops[::-1], D[n][m]

def repeat_info(ref, hyp):
    """Check hyp prefix = ref length chunk; count occurrences of ref (with <=1 sub tolerance handled loosely:
    exact token-sequence search) in hyp; also longest repeated chunk of ref inside hyp tail."""
    ref_t, hyp_t = tuple(ref), tuple(hyp)
    n = len(ref_t)
    occ = []
    for k in range(0, len(hyp_t)-n+1):
        chunk = hyp_t[k:k+n]
        # hamming distance to ref
        d = sum(1 for a, b in zip(chunk, ref_t) if a != b)
        if d <= 1:
            occ.append({"pos": k, "hamming_to_ref": d})
    # first n phones hamming
    return occ

ARMS = {
    "STEP3TRIM2-S11": "SEQSTEP3TRIM2-S11DE-EMA",
    "TRIM-S11(parent,step2)": "SEQTRIM-S11DE-EMA",
    "STEP3TRIM-S11": "SEQSTEP3TRIM-S11DE-EMA",
    "STEP3-S11(L1)": "SEQSTEP3-S11DE-EMA",
    "QDEREPLAY2-S11(corrected)": "SEQQDEREPLAY2-S11DE-EMA",
    "SEQDEREPLAY-S11": "SEQDEREPLAY-S11DE-EMA",
    "DEACQ-S11(step0)": "DEACQ-S11E500-EMA",
    "STEP3L2-S11": "SEQSTEP3L2-S11DE-EMA",
}

try:
    from stit import speech_bounds
    HAVE_STIT = True
except Exception as e:
    HAVE_STIT = False
    speech_bounds = None
    print(f"STIT import failed: {e}")

try:
    import soundfile as sf
    HAVE_SF = True
except Exception:
    HAVE_SF = False

def wav_info(path):
    info = {"path": str(path), "exists": Path(path).exists()}
    if not info["exists"]:
        return info
    if HAVE_SF:
        try:
            gi = sf.info(str(path))
            info["sf_duration_s"] = round(gi.frames / gi.samplerate, 4) if gi.samplerate else None
            info["sf_samplerate"] = gi.samplerate
            info["sf_frames"] = gi.frames
        except Exception as e:
            info["sf_error"] = f"{type(e).__name__}: {e}"
    if HAVE_STIT and speech_bounds is not None:
        try:
            b = speech_bounds.measure_file(str(path))
            info["bounds"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in b.items()}
        except Exception as e:
            info["bounds_error"] = f"{type(e).__name__}: {e}"
    return info

out = {"target_file": TARGET_FN, "arms": {}, "have_stit": HAVE_STIT, "have_soundfile": HAVE_SF}
recs = {}

for label, arm_dir in ARMS.items():
    rec, p = load_rec(arm_dir)
    recs[label] = rec
    entry = {"dir": arm_dir, "recognition_exists": rec is not None}
    if rec is None:
        out["arms"][label] = entry
        continue
    entry["status"] = rec.get("status")
    entry["valid_languages"] = rec.get("valid_languages")
    entry["max_real_per"] = rec.get("max_real_per")
    entry["n_items"] = len(rec.get("items") or [])
    gen_dir = ROOT / arm_dir / "gen_de500"
    # eval manifest + eos traces + results for target
    man = None
    mp = gen_dir / "eval_manifest.jsonl"
    if mp.exists():
        for line in mp.read_text().splitlines():
            if TARGET_FN in line:
                man = json.loads(line)
                break
    entry["eval_manifest_target"] = man
    eos = None
    ep = gen_dir / "eos_traces.jsonl"
    if ep.exists():
        for line in ep.read_text().splitlines():
            if TARGET_FN in line:
                t = json.loads(line)
                e = t.get("eos") or []
                first_cross = next((i for i, v in enumerate(e) if v > 0), None)
                eos = {"len": len(e), "max": round(max(e), 3) if e else None,
                       "argmax": e.index(max(e)) if e else None,
                       "first_above0_frame": first_cross,
                       "last_value": round(e[-1], 3) if e else None,
                       "values_frames_18_30": [round(x, 3) for x in e[18:31]],
                       "values_frames_0_5": [round(x, 3) for x in e[:6]]}
                break
    entry["eos_target"] = eos
    # results.json entry (structure varies; search recursively for filename)
    rp = gen_dir / "results.json"
    res_hit = None
    if rp.exists():
        try:
            rj = json.loads(rp.read_text())
            entry["results_top_keys"] = list(rj.keys())[:15] if isinstance(rj, dict) else type(rj).__name__
            # look for per-item list
            def find(obj, depth=0):
                if depth > 4: return None
                if isinstance(obj, dict):
                    if obj.get("filename") == TARGET_FN:
                        return obj
                    for v in obj.values():
                        r = find(v, depth+1)
                        if r is not None: return r
                elif isinstance(obj, list):
                    for v in obj:
                        r = find(v, depth+1)
                        if r is not None: return r
                return None
            res_hit = find(rj)
        except Exception as e:
            entry["results_error"] = f"{type(e).__name__}: {e}"
    entry["results_target"] = res_hit
    # target item row
    items = {(str(i["language"]), str(i["filename"]), str(i.get("seed"))): i for i in rec["items"]}
    tkey = ("de", TARGET_FN, "11")
    t = items.get(tkey)
    if t is None:
        # any seed?
        cand = [k for k in items if k[1] == TARGET_FN]
        entry["target_item_missing_seed11_candidates"] = [list(c) for c in cand]
        out["arms"][label] = entry
        continue
    ref, hyp = t.get("ref") or [], t.get("hyp") or []
    ops, dist = align_ops(ref, hyp)
    entry["target_item"] = {
        "filename": t["filename"], "language": t["language"], "seed": t.get("seed"),
        "condition": t.get("condition"),
        "ref": ref, "ref_ipa_joined": " ".join(ref),
        "hyp": hyp, "hyp_ipa_joined": " ".join(hyp),
        "ref_len": t["ref_len"], "hyp_len": len(hyp), "edits": t["edits"],
        "PER": round(t["edits"]/t["ref_len"], 4) if t["ref_len"] else None,
        "frames": t.get("frames"), "hit_max_frames": bool(t.get("hit_max_frames")),
        "align_dist": dist,
        "n_match": sum(1 for o,_,_ in ops if o=="match"),
        "n_sub": sum(1 for o,_,_ in ops if o=="sub"),
        "n_del": sum(1 for o,_,_ in ops if o=="del"),
        "n_ins": sum(1 for o,_,_ in ops if o=="ins"),
        "ref_occurrences_in_hyp_hamming<=1": repeat_info(ref, hyp),
        "hyp_prefix_is_ref_with_hamming": sum(1 for a,b in zip(hyp[:len(ref)], ref) if a!=b) if hyp else None,
    }
    wav = gen_dir / "wav" / f"upb_true_cfg2__{TARGET_FN}__s11.wav"
    entry["wav_target"] = wav_info(wav)
    # panel-level stats for this arm: PER>1 count, ref_len rank of target
    pers = []
    for k, it in items.items():
        if it.get("ref_len"):
            pers.append((it["edits"]/it["ref_len"], k, it["ref_len"], it["edits"], len(it.get("hyp") or []), bool(it.get("hit_max_frames"))))
    pers_s = sorted(pers, reverse=True)
    rlens = sorted((it["ref_len"] for it in items.values()))
    entry["panel"] = {
        "n_PER_gt_1": sum(1 for x in pers if x[0] > 1.0),
        "n_PER_gt_0.5": sum(1 for x in pers if x[0] > 0.5),
        "top5_PER": [[round(x[0],3), x[1][1], x[2], x[3], x[4], x[5]] for x in pers_s[:5]],
        "target_ref_len_rank_ascending": 1 + sum(1 for r in rlens if r < t["ref_len"]),
        "n_units_ref_len_le_20": sum(1 for r in rlens if r <= 20),
        "min_ref_len": rlens[0] if rlens else None,
        "median_ref_len": rlens[len(rlens)//2] if rlens else None,
        "total_ref_phones": sum(rlens),
        "total_edits": sum(it["edits"] for it in items.values()),
    }
    out["arms"][label] = entry

# ref + prompt audio files (from STEP3TRIM2 manifest; verify same in other arms)
man0 = (out["arms"].get("STEP3TRIM2-S11") or {}).get("eval_manifest_target") or {}
out["manifest_consistency"] = {}
for label in ARMS:
    m = (out["arms"].get(label) or {}).get("eval_manifest_target")
    out["manifest_consistency"][label] = None if m is None else {
        "audio": m.get("audio"), "prompt_audio": m.get("prompt_audio"),
        "duration_field": m.get("duration"), "speaker": m.get("speaker"),
        "ipa": m.get("ipa"), "prompt_policy": m.get("prompt_policy"), "split": m.get("split")}
ref_audio = man0.get("audio"); prompt_audio = man0.get("prompt_audio")
out["ref_audio_info"] = wav_info(ref_audio) if ref_audio else {"path": None}
out["prompt_audio_info"] = wav_info(prompt_audio) if prompt_audio else {"path": None}

# manifest duration vs ref_len sanity for STEP3TRIM2 panel (first 5 + target)
mp = ROOT / "SEQSTEP3TRIM2-S11DE-EMA" / "gen_de500" / "eval_manifest.jsonl"
if mp.exists():
    rows = [json.loads(l) for l in mp.read_text().splitlines() if l.strip()]
    rec0 = None
    by_fn = {}
    r0 = recs.get("STEP3TRIM2-S11")
    if r0:
        by_fn = {i["filename"]: i for i in r0["items"]}
    samp = []
    for m in rows:
        it = by_fn.get(m["filename"])
        samp.append({"filename": m["filename"], "duration_field": m.get("duration"),
                     "ref_len": it["ref_len"] if it else None})
    samp_sorted = sorted(samp, key=lambda x: (x["ref_len"] or 10**9))
    out["manifest_duration_check"] = {"n": len(samp), "shortest10": samp_sorted[:10],
                                      "target": [s for s in samp if s["filename"]==TARGET_FN]}

# ---- base-rate scan: every DE recognition on this worker for target (any seed) ----
scan = []
for pres in sorted(ROOT.glob("*DE*_preserve/recognition.json")) + sorted(ROOT.glob("*DE-EMA_preserve/recognition.json")):
    try:
        d = json.loads(pres.read_text())
    except Exception:
        continue
    for it in d.get("items") or []:
        if it.get("filename") == TARGET_FN and it.get("language") == "de":
            scan.append({"preserve": str(pres.parent.name), "seed": it.get("seed"),
                         "PER": round(it["edits"]/it["ref_len"], 4) if it.get("ref_len") else None,
                         "edits": it.get("edits"), "ref_len": it.get("ref_len"),
                         "hyp_len": len(it.get("hyp") or []), "frames": it.get("frames"),
                         "hit_max": bool(it.get("hit_max_frames"))})
out["base_rate_scan"] = sorted(scan, key=lambda x: (str(x["seed"]), x["PER"] or 0))

# ---- gate sensitivity: STEP3TRIM2 vs TRIM (primary) and vs DEACQ (secondary) ----
def paired_arrays(cand_label, base_label):
    rc, rb = recs.get(cand_label), recs.get(base_label)
    if rc is None or rb is None: return None
    ic = {(str(i["language"]), str(i["filename"]), str(i.get("seed"))): i for i in rc["items"]}
    ib = {(str(i["language"]), str(i["filename"]), str(i.get("seed"))): i for i in rb["items"]}
    keys = sorted(set(ic) & set(ib))
    rows = []
    for k in keys:
        a, b = ic[k], ib[k]
        rows.append({"key": k,
                     "diff": a["edits"]/a["ref_len"] - b["edits"]/b["ref_len"],
                     "ce": a["edits"], "be": b["edits"], "ref": a["ref_len"],
                     "cper": a["edits"]/a["ref_len"], "bper": b["edits"]/b["ref_len"]})
    return rows

def boot_ci(vals_fn, n=100, B=20000, seed=12345):
    # vals_fn(indices) -> statistic; paired resample with replacement
    import random
    rng = random.Random(seed)
    stats = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        stats.append(vals_fn(idx))
    stats.sort()
    lo = stats[int(0.025*B)]; hi = stats[int(0.975*B)-1] if int(0.975*B) < B else stats[-1]
    return round(lo, 4), round(hi, 4)

def trimmed_mean(diffs, frac):
    s = sorted(diffs); k = int(frac*len(s))
    core = s[k:len(s)-k] if k else s
    return sum(core)/len(core)

def winsorized_mean(diffs, frac):
    s = sorted(diffs); k = int(frac*len(s))
    lo, hi = s[k], s[-1-k]
    return sum(min(max(x, lo), hi) for x in s)/len(s)

def forms_for(rows):
    diffs = [r["diff"] for r in rows]
    n = len(rows)
    def mean_idx(idx): return sum(diffs[i] for i in idx)/len(idx)
    def pooled_idx(idx):
        ce = sum(rows[i]["ce"] for i in idx); be = sum(rows[i]["be"] for i in idx); rf = sum(rows[i]["ref"] for i in idx)
        return ce/rf - be/rf
    def pooled_start(idx): return pooled_idx(idx)  # same
    def trim5_idx(idx): return trimmed_mean([diffs[i] for i in idx], 0.05)
    def trim1_idx(idx): return trimmed_mean([diffs[i] for i in idx], 0.01)
    def wins5_idx(idx): return winsorized_mean([diffs[i] for i in idx], 0.05)
    def clip1_idx(idx):
        return sum(min(rows[i]["cper"],1.0)-min(rows[i]["bper"],1.0) for i in idx)/len(idx)
    allidx = list(range(n))
    res = {}
    specs = [("mean_utt_PREREGISTERED", mean_idx), ("pooled", pooled_idx),
             ("trimmed5pct_symmetric", trim5_idx), ("trimmed1pct_symmetric", trim1_idx),
             ("winsorized5pct", wins5_idx), ("per_clipped_at_1.0", clip1_idx)]
    for name, fn in specs:
        pt = fn(allidx)
        lo, hi = boot_ci(fn, n=n, B=20000, seed=rng_seed)
        res[name] = {"point": round(pt, 4), "ci95": [lo, hi],
                     "analog_gate_point<=0.015_CIup<=0.020": bool(pt <= 0.015 and hi <= 0.020)}
    # LOO for mean + pooled
    loo_mean, loo_pool = [], []
    tot_ce = sum(r["ce"] for r in rows); tot_be = sum(r["be"] for r in rows); tot_ref = sum(r["ref"] for r in rows)
    sd = sum(diffs)
    for i, r in enumerate(rows):
        loo_mean.append((sd - r["diff"])/(n-1))
        loo_pool.append(((tot_ce-r["ce"])-(tot_be-r["be"]))/(tot_ref-r["ref"]))
    ti = next((i for i, r in enumerate(rows) if r["key"][1]==TARGET_FN), None)
    res["loo"] = {"mean_utt_without_target": round(loo_mean[ti],4) if ti is not None else None,
                  "pooled_without_target": round(loo_pool[ti],4) if ti is not None else None,
                  "loo_mean_range": [round(min(loo_mean),4), round(max(loo_mean),4)],
                  "loo_pooled_range": [round(min(loo_pool),4), round(max(loo_pool),4)],
                  "n_loo_mean_pass_analog_point_only": sum(1 for x in loo_mean if x <= 0.015)}
    # influence shares
    top = sorted(rows, key=lambda r: r["diff"], reverse=True)[:6]
    res["top_diffs"] = [{"key": list(r["key"]), "diff": round(r["diff"],3), "cper": round(r["cper"],3),
                          "bper": round(r["bper"],3), "ref": r["ref"], "cedits": r["ce"], "bedits": r["be"]} for r in top]
    res["W_T_B"] = [sum(1 for r in rows if r["diff"]>1e-12), sum(1 for r in rows if abs(r["diff"])<=1e-12), sum(1 for r in rows if r["diff"]<-1e-12)]
    res["target_share_of_mean_delta_pct"] = None
    if ti is not None and sd:
        res["target_share_of_mean_delta_pct"] = round(100*rows[ti]["diff"]/sd, 1)
    res["target_share_of_pooled_excess_edits_pct"] = None
    excess = tot_ce - tot_be
    if ti is not None and excess:
        res["target_share_of_pooled_excess_edits_pct"] = round(100*(rows[ti]["ce"]-rows[ti]["be"])/excess, 1)
    res["pooled_counts"] = {"cand_edits": tot_ce, "base_edits": tot_be, "refs": tot_ref,
                            "cand_pooled": round(tot_ce/tot_ref,4), "base_pooled": round(tot_be/tot_ref,4)}
    return res

gate = {}
for cand, base, lbl in [("STEP3TRIM2-S11","TRIM-S11(parent,step2)","vs_SEQTRIM_step2parent"),
                        ("STEP3TRIM2-S11","DEACQ-S11(step0)","vs_DEACQ_step0anchor"),
                        ("STEP3TRIM2-S11","STEP3TRIM-S11","vs_STEP3TRIM_untrimmed_donor")]:
    rows = paired_arrays(cand, base)
    gate[lbl] = {"n": len(rows) if rows else 0}
    if rows:
        gate[lbl]["forms"] = forms_for(rows)
        # influence curve: LOO mean sorted
        gate[lbl]["loo_mean_sorted_extremes"] = None
out["gate_sensitivity"] = gate

OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(f"WROTE {OUT}")

# CSVs
rows_csv = []
for label, e in out["arms"].items():
    t = e.get("target_item") or {}
    w = e.get("wav_target") or {}
    b = w.get("bounds") or {}
    rows_csv.append({"arm": label, "dir": e.get("dir"), "PER": t.get("PER"), "edits": t.get("edits"),
                     "ref_len": t.get("ref_len"), "hyp_len": t.get("hyp_len"),
                     "n_match": t.get("n_match"), "n_sub": t.get("n_sub"), "n_del": t.get("n_del"), "n_ins": t.get("n_ins"),
                     "frames": t.get("frames"), "hit_max_frames": t.get("hit_max_frames"),
                     "ref_occurrences_hamming<=1": len(t.get("ref_occurrences_in_hyp_hamming<=1") or []) if t else None,
                     "wav_total_s(bound)": b.get("total_s"), "wav_lead_s": b.get("lead_s_est"),
                     "wav_speech_end_s": b.get("speech_end_s_est"), "wav_trail_s": b.get("trail_s_est"),
                     "wav_sf_duration_s": w.get("sf_duration_s"),
                     "eos_len": (e.get("eos_target") or {}).get("len"),
                     "eos_first_above0": (e.get("eos_target") or {}).get("first_above0_frame"),
                     "ref_ipa": t.get("ref_ipa_joined"), "hyp_ipa": t.get("hyp_ipa_joined")})
with open(OUT.with_suffix(".csv"), "w", newline="") as f:
    wtr = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys())); wtr.writeheader(); wtr.writerows(rows_csv)
print("WROTE", OUT.with_suffix(".csv"))
# gate sensitivity csv
grows = []
for lbl, g in gate.items():
    for form, v in (g.get("forms") or {}).items():
        if not isinstance(v, dict) or "point" not in v: continue
        grows.append({"contrast": lbl, "form": form, "point": v["point"], "ci_lo": v["ci95"][0], "ci_hi": v["ci95"][1],
                      "analog_pass": v["analog_gate_point<=0.015_CIup<=0.020"]})
with open(str(OUT).replace(".json", "_gate.csv"), "w", newline="") as f:
    wtr = csv.DictWriter(f, fieldnames=list(grows[0].keys())); wtr.writeheader(); wtr.writerows(grows)
print("WROTE", str(OUT).replace(".json", "_gate.csv"))
