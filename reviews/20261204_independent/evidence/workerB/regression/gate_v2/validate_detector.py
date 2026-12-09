#!/usr/bin/env python3
"""Gate v2 detector validation, acceptance criteria D1-D6 of regression/adapt_gate_v2_RULE.md §3 (pre-registered).
usage: validate_detector.py OUT_DIR   (CPU; writes OUT_DIR/validation.json, rows.jsonl; refuses an existing OUT_DIR)"""
import json, sys, collections, hashlib
from pathlib import Path
import numpy as np, soundfile as sf
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"; D = S / "regression/short_utterance_20261202"
sys.path[:0] = [str(Path(__file__).resolve().parent), str(D), str(S / "fable-experiments"), str(S / "fable-experiments/bin")]
import speech_bounds as SB
from listening_pack import load_timed, locate, read_mono
import leak as LK
from upb_iface.ipa import phone_string
from upb_iface.data import read_manifest
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
RUNS = E / "worker-runtime/dgx2/runs"
CTC = sorted((E / "upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots").glob("*"))[0]
timed = load_timed(CTC)
FINAL = set("p t k q ʔ f s ʃ x χ h θ ħ ç c ʈ".split()) | {"ts", "tʃ", "t͡s", "t͡ʃ"}
rows_f = open(OUT / "rows.jsonl", "w")
def ref_end(wv, sr, ipa):
    ph = phone_string(ipa)
    if len(ph) < 2: return None, ph
    hyp = timed(wv, sr); heard, tend, how = locate(timed, wv, sr, ipa, len(ph) - 1)
    if tend is None or how != "aligned": return None, ph
    pre = "".join(p for p, t in hyp if t <= tend + 0.03)
    return (tend if LK.score(pre, ipa, "")["per"] < 0.5 else None), ph
def last_phone(ph):
    p = ph[-1] if not isinstance(ph, str) else ph.split()[-1]
    return p.replace("ː", "")
def h(s): return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
def log(kind, **kw): rows_f.write(json.dumps({"set": kind, **kw}, ensure_ascii=False) + "\n"); rows_f.flush()
R = {}
# ---------------- D1 real recordings
man = list(read_manifest(S / "run/ta3_x/eval.jsonl", 0, [])) + list(read_manifest(S / "run/kab1c_x/eval.jsonl", 0, []))
quota = {"cs": 20, "de": 20, "en": 20, "es": 20, "fr": 20, "it": 20, "kab": 40, "ta": 40}
seen, sel = set(), collections.defaultdict(list)
for r in sorted(man, key=lambda r: h(r["filename"])):
    lg = r["language"]
    if lg in quota and len(sel[lg]) < quota[lg] and r["filename"] not in seen and Path(r["audio"]).exists():
        seen.add(r["filename"]); sel[lg].append(r)
d1 = []
for lg, rs in sorted(sel.items()):
    for r in rs:
        wv, sr = read_mono(r["audio"]); x = np.asarray(wv, dtype=np.float64).reshape(-1)
        te, ph = ref_end(wv, sr, r["ipa"]); m = SB.measure(x, sr)
        rec = {"file": r["filename"], "lang": lg, "ref_end": te, "end": m["speech_end_s_est"], "found": m["speech_found"],
               "final_cons": last_phone(ph) in FINAL if len(ph) else False, "x": x, "sr": sr, "m": m}
        d1.append(rec); log("D1", **{k: v for k, v in rec.items() if k not in ("x", "m")}, err=None if te is None or m["speech_end_s_est"] is None else round(m["speech_end_s_est"] - te, 3))
acc = [r for r in d1 if r["ref_end"] is not None and r["found"]]
err = np.array([r["end"] - r["ref_end"] for r in acc]); fc = [r for r in acc if r["final_cons"]]
fce = np.array([r["end"] - r["ref_end"] for r in fc]) if fc else np.array([])
early = float(np.mean(err < -0.10)) if len(err) else None; fce_early = float(np.mean(fce < -0.10)) if len(fce) else None
R["D1"] = {"n_clips": len(d1), "n_accepted": len(acc), "not_found": sum(not r["found"] for r in d1), "early_cut_rate": early,
           "median_err_s": float(np.median(err)) if len(err) else None, "p90_err_s": float(np.percentile(err, 90)) if len(err) else None,
           "final_consonant_n": len(fc), "final_consonant_early_rate": fce_early,
           "by_lang": {lg: {"n": int(sum(r["lang"] == lg for r in acc)), "median_err": round(float(np.median([r["end"] - r["ref_end"] for r in acc if r["lang"] == lg])), 3) if any(r["lang"] == lg for r in acc) else None} for lg in quota}}
R["D1"]["pass"] = bool(len(err) and early <= 0.03 and -0.05 <= R["D1"]["median_err_s"] <= 0.40 and (len(fc) < 20 or fce_early <= 0.05))
# ---------------- D2 quiet
rng = np.random.default_rng(7); d2 = {"a": [], "b": []}
for r in d1:
    if not r["found"]: continue
    for g in (-20.0, -30.0):
        y = r["x"] * 10 ** (g / 20); ma = SB.measure(y, r["sr"])
        noise = rng.standard_normal(len(y)) * 10 ** (-75 / 20); mb = SB.measure(y + noise, r["sr"])
        for k, mm in (("a", ma), ("b", mb)):
            d2[k].append((mm["speech_found"], None if not mm["speech_found"] else abs(mm["speech_end_s_est"] - r["end"])))
            log("D2" + k, file=r["file"], gain=g, found=mm["speech_found"], shift=d2[k][-1][1])
def frac_found(v): return float(np.mean([f for f, _ in v])) if v else None
def frac_within(v, t): return float(np.mean([s is not None and s <= t for f, s in v])) if v else None
R["D2"] = {"a_found": frac_found(d2["a"]), "a_within_0.04": frac_within(d2["a"], 0.04), "b_found": frac_found(d2["b"]), "b_within_0.10": frac_within(d2["b"], 0.10)}
R["D2"]["pass"] = bool(R["D2"]["a_found"] == 1.0 and R["D2"]["a_within_0.04"] >= 0.97 and R["D2"]["b_found"] >= 0.97 and R["D2"]["b_within_0.10"] >= 0.90)
# ---------------- D3 synthetic
ok_app, ok_cut = [], []
for r in d1:
    if not r["found"]: continue
    sr = r["sr"]; e = SB.frame_levels(r["x"], sr, 0.02); lvl = 10 ** (np.percentile(e, 10) / 20)
    for L in (0.5, 1.0, 3.0):
        y = np.concatenate([r["x"], rng.standard_normal(int(L * sr)) * lvl]); m = SB.measure(y, sr)
        ok_app.append(m["speech_found"] and abs((m["trail_s_est"] - r["m"]["trail_s_est"]) - L) <= 0.06)
        log("D3_append", file=r["file"], L=L, d_trail=None if not m["speech_found"] else round(m["trail_s_est"] - r["m"]["trail_s_est"], 3))
    if r["ref_end"] is not None and r["ref_end"] > 1.0:
        cut = r["ref_end"] - 0.5; y = r["x"][: int(cut * sr)]; m = SB.measure(y, sr)
        ok_cut.append(m["speech_found"] and m["speech_end_s_est"] <= cut + 0.06)
        log("D3_cut", file=r["file"], cut=round(cut, 3), end=m["speech_end_s_est"])
R["D3"] = {"append_ok": float(np.mean(ok_app)) if ok_app else None, "n_append": len(ok_app), "cut_ok": float(np.mean(ok_cut)) if ok_cut else None, "n_cut": len(ok_cut)}
R["D3"]["pass"] = bool(ok_app and ok_cut and R["D3"]["append_ok"] >= 0.95 and R["D3"]["cut_ok"] >= 0.95)
# ---------------- generated-audio helpers
def evrun(prefix): return sorted(RUNS.glob(prefix + "-2*"))[-1]
def recs(ev):
    res = json.load(open(ev / "gen/results.json")); per = json.load(open(ev / "gen/per.json"))
    P = {(x["condition"].split("@")[0], x["condition"].split("@")[1], x["filename"], x["seed"]): x for x in per["items"]}
    return {(x["model"], x["role"], x["filename"], x["seed"]): (x, P.get((x["model"], x["role"], x["filename"], x["seed"]))) for x in res["records"]}
def stit_active(ev):
    st = S / "regression/adapt_gate_work/stit" / ev.name / "obs_audio.jsonl"; A = {}
    for l in open(st):
        o = json.loads(l)
        if o["measure"] == "active_s_est": A[(o["system"], o["item"])] = o["value"]
    return A
# ---------------- D4 quiet generated outputs
d4 = []
for pref in ("PX-kab-eval", "PX-ta-eval"):
    ev = evrun(pref); RC = recs(ev); A = stit_active(ev)
    for (m, role, f, s), (x, p) in RC.items():
        if p is None or len(p["hyp"]) < 3: continue
        if A.get((m, f"{role}/{f}#s{s}")) == 0.0:
            mm = SB.measure_file(ev / "gen" / x["file"]); d4.append(bool(mm["speech_found"]))
            log("D4", ev=ev.name, model=m, item=f"{role}/{f}#s{s}", hyp_len=len(p["hyp"]), found=mm["speech_found"], eff=mm["effective_speech_s_est"])
R["D4"] = {"n": len(d4), "found_rate": float(np.mean(d4)) if d4 else None}
R["D4"]["pass"] = bool(d4 and R["D4"]["found_rate"] >= 0.95)
# ---------------- D5 generated boundary accuracy
d5 = []
for pref, models in (("PX-kab-eval", ("base", "t4000")), ("PX-ta-eval", ("base", "lora4000"))):
    ev = evrun(pref); RC = recs(ev)
    for mdl in models:
        ks = sorted([k for k in RC if k[0] == mdl and k[1] == "eval_replay"], key=lambda k: h(f"{k[2]}{k[3]}"))[:150]
        for k in ks:
            x, p = RC[k]; wv, sr = read_mono(ev / "gen" / x["file"]); te, ph = ref_end(wv, sr, x["ipa"])
            mm = SB.measure(np.asarray(wv, dtype=np.float64).reshape(-1), sr)
            if te is not None and mm["speech_found"]:
                d5.append(mm["speech_end_s_est"] - te)
            log("D5", ev=ev.name, model=mdl, item=f"{k[1]}/{k[2]}#s{k[3]}", ref_end=te, end=mm["speech_end_s_est"])
d5 = np.array(d5)
R["D5"] = {"n_accepted": len(d5), "early_cut_rate": float(np.mean(d5 < -0.10)) if len(d5) else None, "median_err_s": float(np.median(d5)) if len(d5) else None,
           "p90_err_s": float(np.percentile(d5, 90)) if len(d5) else None}
R["D5"]["pass"] = bool(len(d5) >= 100 and R["D5"]["early_cut_rate"] <= 0.03 and -0.05 <= R["D5"]["median_err_s"] <= 0.40)
# ---------------- D6 known premature stops
def last_missing(p):
    ref, hyp = p["ref"], p["hyp"]
    if not hyp: return True
    return ref[-1] not in hyp[-3:]
def eff_ratio(ev, xa, xb):
    a = SB.measure_file(ev / "gen" / xa["file"]); b = SB.measure_file(ev / "gen" / xb["file"])
    if not b["speech_found"] or (b["effective_speech_s_est"] or 0) < 0.3: return None
    return -1.0 if not a["speech_found"] else a["effective_speech_s_est"] / b["effective_speech_s_est"] - 1
d6 = {"i": [], "ii": []}
ev = evrun("PX-ta-eval"); RC = recs(ev)
for (m, role, f, s), (x, p) in RC.items():
    if m != "lora4000eh" or role != "eval_replay" or p is None: continue
    bx, bp = RC.get(("base", role, f, s), (None, None))
    if bp is None or not last_missing(p) or last_missing(bp): continue
    r = eff_ratio(ev, x, bx)
    if r is not None: d6["i"].append(r); log("D6i", item=f"{role}/{f}#s{s}", ratio=round(r, 3))
for pref, mdl in (("B9-ta3-eval", "replay1500"), ("K1-kab1b-eval-2", "replay4000"), ("B11-ta3-eval", "lora4000")):
    ev = evrun(pref); RC = recs(ev)
    for (m, role, f, s), (x, p) in RC.items():
        if m != mdl or x["frames"] > 3: continue
        bx, _ = RC.get(("base", role, f, s), (None, None))
        if bx is None: continue
        r = eff_ratio(ev, x, bx)
        if r is not None: d6["ii"].append(r); log("D6ii", ev=ev.name, model=mdl, item=f"{role}/{f}#s{s}", ratio=round(r, 3))
R["D6"] = {k: {"n": len(v), "detected_rate": float(np.mean(np.array(v) < -0.10)) if v else None} for k, v in d6.items()}
R["D6"]["pass"] = bool(all(v["n"] >= 5 and v["detected_rate"] >= 0.90 for k, v in R["D6"].items() if k in ("i", "ii")))
R["status"] = "VALID" if all(R[k]["pass"] for k in ("D1", "D2", "D3", "D4", "D5", "D6")) else "NOT_VALID"
R["detector"] = SB.evaluator(); R["rule"] = "regression/adapt_gate_v2_RULE.md §3"
json.dump(R, open(OUT / "validation.json", "w"), indent=1, default=float)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "by_lang"}) for k, v in R.items()}, indent=1, default=float))
