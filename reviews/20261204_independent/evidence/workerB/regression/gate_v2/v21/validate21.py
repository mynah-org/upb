#!/usr/bin/env python3
"""Gate v2.1 detector validation on FRESH items (PREREG_v21.md; criteria D1-D6 there). CPU.
usage: validate21.py OUT_DIR   (refuses an existing OUT_DIR). Reference end of speech = Silero VAD (independent of the
recogniser the hybrid uses); the recogniser last-reference-phone end is reported, not deciding (circular)."""
import json, sys, collections, hashlib, subprocess
from pathlib import Path
import numpy as np, soundfile as sf
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"; RUNS = E / "worker-runtime/dgx2/runs"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(S / "fable-experiments"), str(S / "fable-experiments/bin")]
import speech_bounds as SB, ctc_span as CS
from upb_iface.ipa import phone_string
from upb_iface.data import read_manifest
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False); (OUT / "wav").mkdir()
V2 = [json.loads(l) for l in open(S / "regression/gate_v2/detector_validation/rows.jsonl")]
used_real = {r["file"] for r in V2 if r["set"] == "D1"}
used_gen = {(r["ev"], r["model"], r["item"]) for r in V2 if r["set"] in ("D4", "D5")}
used_gen_items = {r["item"].split("/", 1)[1].rsplit("#s", 1)[0] for r in V2 if r["set"] == "D5"}
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
FINAL = set("p t k q ʔ f s ʃ x χ h θ ħ ç c ʈ".split())
rows = open(OUT / "rows.jsonl", "w")
def log(**kw): rows.write(json.dumps(kw, ensure_ascii=False) + "\n"); rows.flush()
def hyb(x, sr):
    s, e, k = CS.span(x, sr); return SB.measure_hybrid(x, sr, s, e)
clips = {}   # key -> path for VAD
def keep(key, path): clips[key] = str(path)
# ---------- D1 real (fresh rows)
man = list(read_manifest(S / "run/ta3_x/eval.jsonl", 0, [])) + list(read_manifest(S / "run/kab1c_x/eval.jsonl", 0, []))
quota = {"cs": 20, "de": 20, "en": 20, "es": 20, "fr": 20, "it": 20, "kab": 40, "ta": 40}; sel = collections.defaultdict(list); seen = set()
for r in sorted(man, key=lambda r: h(r["filename"])):
    lg = r["language"]
    if lg in quota and len(sel[lg]) < quota[lg] and r["filename"] not in used_real and r["filename"] not in seen and Path(r["audio"]).exists():
        seen.add(r["filename"]); sel[lg].append(r)
D1 = []
for lg, rs in sorted(sel.items()):
    for r in rs:
        x, sr = sf.read(r["audio"], dtype="float64", always_2d=True); x = x.mean(1); m = hyb(x, sr); ph = phone_string(r["ipa"])
        key = f"real/{r['filename']}"; keep(key, r["audio"])
        D1.append({"key": key, "lang": lg, "x": x, "sr": sr, "m": m, "final": bool(ph) and ph[-1] in FINAL})
# ---------- D2 quiet / noisy-quiet, D3 synthetic (on fresh D1 clips)
rng = np.random.default_rng(11); D2 = {"a": [], "b": []}; D3a, D3c = [], []
for c in D1:
    if not c["m"]["speech_found"]: continue
    x, sr, end0 = c["x"], c["sr"], c["m"]["speech_end_s_est"]
    for g in (-20.0, -30.0):
        y = x * 10 ** (g / 20); ma = hyb(y, sr); mb = hyb(y + rng.standard_normal(len(y)) * 10 ** (-75 / 20), sr)
        for k, mm in (("a", ma), ("b", mb)):
            sh = None if not mm["speech_found"] else abs(mm["speech_end_s_est"] - end0); D2[k].append((mm["speech_found"], sh))
            log(set="D2" + k, key=c["key"], gain=g, found=mm["speech_found"], shift=sh)
    lvl = 10 ** (np.percentile(SB.frame_levels(x, sr, 0.02), 10) / 20)
    for L in (0.5, 1.0, 3.0):
        y = np.concatenate([x, rng.standard_normal(int(L * sr)) * lvl]); mm = hyb(y, sr)
        ok = mm["speech_found"] and abs((mm["trail_s_est"] - c["m"]["trail_s_est"]) - L) <= 0.06; D3a.append(ok)
        log(set="D3_append", key=c["key"], L=L, ok=ok)
    c["cut_candidate"] = True
# ---------- D4 quiet generated (fresh evaluation runs)
def recs(ev):
    res = json.load(open(ev / "gen/results.json")); per = json.load(open(ev / "gen/per.json"))
    P = {(x["condition"].split("@")[0], x["condition"].split("@")[1], x["filename"], x["seed"]): x for x in per["items"]}
    return {(x["model"], x["role"], x["filename"], x["seed"]): (x, P.get((x["model"], x["role"], x["filename"], x["seed"]))) for x in res["records"]}
D4 = []
for name in ("K1-kab1b-eval-2-20261204T022144Z", "KC-kab1c-twin-eval-20261204T065758Z", "B9-ta3-eval-20261203T221345Z", "B11-ta3-eval-20261204T034926Z"):
    ev = RUNS / name; RC = recs(ev); A = {}
    for l in open(S / "regression/adapt_gate_work/stit" / name / "obs_audio.jsonl"):
        o = json.loads(l)
        if o["measure"] == "active_s_est": A[(o["system"], o["item"])] = o["value"]
    for (m, role, f, s), (x, p) in RC.items():
        it = f"{role}/{f}#s{s}"
        if p is None or len(p["hyp"]) < 3 or A.get((m, it)) != 0.0: continue
        a, sr = sf.read(str(ev / "gen" / x["file"]), dtype="float64", always_2d=True); mm = hyb(a.mean(1), sr)
        D4.append(bool(mm["speech_found"])); log(set="D4", ev=name, model=m, item=it, found=mm["speech_found"])
# ---------- D5 generated (fresh items of PX-kab / PX-ta replay)
D5 = []
for name, models in (("PX-kab-eval-20261204T084213Z", ("base", "t4000")), ("PX-ta-eval-20261204T105611Z", ("base", "lora4000"))):
    ev = RUNS / name; RC = recs(ev)
    for mdl in models:
        ks = sorted([k for k in RC if k[0] == mdl and k[1] == "eval_replay" and k[2] not in used_gen_items], key=lambda k: h(f"{k[2]}{k[3]}"))[:150]
        for k in ks:
            x, p = RC[k]; path = ev / "gen" / x["file"]; a, sr = sf.read(str(path), dtype="float64", always_2d=True); mm = hyb(a.mean(1), sr)
            key = f"gen/{name}/{mdl}/{k[2]}#s{k[3]}"; keep(key, path); D5.append({"key": key, "model": mdl, "m": mm})
# ---------- D6 (ii) fresh premature stops (<= 3 frames), models not used in v2
D6 = []
for name, mdls in (("B9-ta3-eval-20261203T221345Z", ("lora500", "lora1500")), ("PX-ta-eval-20261204T105611Z", ("lora4000", "lora4000eh")),
                   ("B11-ta3-eval-20261204T034926Z", ("lora1500", "lora2500")), ("K1-kab1b-eval-2-20261204T022144Z", ("lora4000", "table4000"))):
    ev = RUNS / name; RC = recs(ev)
    for (m, role, f, s), (x, p) in RC.items():
        if m not in mdls or x["frames"] > 3 or ("base", role, f, s) not in RC: continue
        bx = RC[("base", role, f, s)][0]
        a, sr = sf.read(str(ev / "gen" / x["file"]), dtype="float64", always_2d=True); ma = hyb(a.mean(1), sr)
        b, sr2 = sf.read(str(ev / "gen" / bx["file"]), dtype="float64", always_2d=True); mb = hyb(b.mean(1), sr2)
        if not mb["speech_found"] or mb["effective_speech_s_est"] < 0.3: continue
        r = -1.0 if not ma["speech_found"] else ma["effective_speech_s_est"] / mb["effective_speech_s_est"] - 1
        D6.append(r); log(set="D6ii", ev=name, model=m, item=f"{role}/{f}#s{s}", ratio=round(r, 3))
# ---------- Silero VAD reference (independent)
with open(OUT / "vad_manifest.jsonl", "w") as f:
    for k, p in clips.items(): f.write(json.dumps({"item": k, "path": p}) + "\n")
venv = Path.home() / "stit-integration/venv-vad/bin/python"
subprocess.run([str(venv), str(Path.home() / "stit-integration/examples/runners/vad_runner.py"), "--manifest", str(OUT / "vad_manifest.jsonl"),
                "--model", str(Path.home() / "stit-integration/vad_model/silero_vad.onnx"), "--out", str(OUT / "vad_obs.jsonl"),
                "--audio-field", "path", "--item-field", "item", "--system", "ref"], check=True)
VT = {}
for l in open(OUT / "vad_obs.jsonl"):
    o = json.loads(l)
    if o.get("measure") == "vad_trail_s" and o.get("value") is not None: VT[o["item"]] = o["value"]
def vad_end(key, total):
    return None if key not in VT else total - VT[key]
def errs(items):
    e = []
    for c in items:
        ve = vad_end(c["key"], c["m"]["total_s"])
        if ve is None or not c["m"]["speech_found"]: log(set="ref_missing", key=c["key"]); continue
        e.append(c["m"]["speech_end_s_est"] - ve); log(set="err", key=c["key"], err=round(e[-1], 3), final=c.get("final"))
    return np.array(e)
# D3 cut: cut each fresh D1 clip at VAD end - 0.5 s
for c in D1:
    ve = vad_end(c["key"], c["m"]["total_s"])
    if ve is None or ve <= 1.0 or not c["m"]["speech_found"]: continue
    cut = ve - 0.5; mm = hyb(c["x"][: int(cut * c["sr"])], c["sr"])
    ok = (not mm["speech_found"]) or mm["speech_end_s_est"] <= cut + 0.06; D3c.append(ok); log(set="D3_cut", key=c["key"], cut=round(cut, 3), end=mm["speech_end_s_est"], ok=ok)
R = {}
e1 = errs(D1); fe = errs([c for c in D1 if c["final"]])
R["D1"] = {"n_clips": len(D1), "n_with_ref": len(e1), "not_found": sum(not c["m"]["speech_found"] for c in D1),
           "early_cut_rate": float(np.mean(e1 < -0.10)), "median_err_s": float(np.median(e1)), "p90_err_s": float(np.percentile(e1, 90)),
           "final_consonant_n": len(fe), "final_consonant_early_rate": float(np.mean(fe < -0.10)) if len(fe) else None}
R["D1"]["pass"] = bool(R["D1"]["early_cut_rate"] <= 0.03 and -0.05 <= R["D1"]["median_err_s"] <= 0.40 and (len(fe) < 20 or R["D1"]["final_consonant_early_rate"] <= 0.05))
ff = lambda v: float(np.mean([f for f, _ in v])); fw = lambda v, t: float(np.mean([s is not None and s <= t for f, s in v]))
R["D2"] = {"a_found": ff(D2["a"]), "a_within_0.04": fw(D2["a"], 0.04), "b_found": ff(D2["b"]), "b_within_0.10": fw(D2["b"], 0.10)}
R["D2"]["pass"] = bool(R["D2"]["a_found"] == 1.0 and R["D2"]["a_within_0.04"] >= 0.97 and R["D2"]["b_found"] >= 0.97 and R["D2"]["b_within_0.10"] >= 0.90)
R["D3"] = {"append_ok": float(np.mean(D3a)), "n_append": len(D3a), "cut_ok": float(np.mean(D3c)) if D3c else None, "n_cut": len(D3c)}
R["D3"]["pass"] = bool(D3c and R["D3"]["append_ok"] >= 0.95 and R["D3"]["cut_ok"] >= 0.95)
R["D4"] = {"n": len(D4), "found_rate": float(np.mean(D4)) if D4 else None}; R["D4"]["pass"] = bool(D4 and R["D4"]["found_rate"] >= 0.95)
e5 = errs(D5); by = {m: errs([c for c in D5 if c["model"] == m]) for m in ("base", "t4000", "lora4000")}
R["D5"] = {"n_with_ref": len(e5), "early_cut_rate": float(np.mean(e5 < -0.10)), "median_err_s": float(np.median(e5)), "p90_err_s": float(np.percentile(e5, 90)),
           "early_by_model": {m: (float(np.mean(v < -0.10)) if len(v) else None, len(v)) for m, v in by.items()}}
R["D5"]["pass"] = bool(len(e5) >= 100 and R["D5"]["early_cut_rate"] <= 0.03 and -0.05 <= R["D5"]["median_err_s"] <= 0.40)
R["D6"] = {"ii_n": len(D6), "ii_detected_rate": float(np.mean(np.array(D6) < -0.10)) if D6 else None}
R["D6"]["pass"] = bool(len(D6) >= 5 and R["D6"]["ii_detected_rate"] >= 0.90)
R["status"] = "VALID" if all(R[k]["pass"] for k in ("D1", "D2", "D3", "D4", "D5", "D6")) else "NOT_VALID"
R["detector"] = SB.hybrid_evaluator(); R["recogniser"] = CS._load()["model_dir"]; R["rule"] = "regression/gate_v2/v21/PREREG_v21.md"
json.dump(R, open(OUT / "validation.json", "w"), indent=1)
print(json.dumps(R, indent=1))
