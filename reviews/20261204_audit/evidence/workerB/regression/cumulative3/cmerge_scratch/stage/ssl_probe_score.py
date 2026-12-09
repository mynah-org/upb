"""Apply the calibrated hidden-state probes (ssl_probe_calib.py) to generated audio and to the real references of a
results.json (generate_acquisition / cpe evaluation format). Every occurrence of a probed symbol is scored at its
recogniser-timed position; p = probability of the retroflex member. Cells: model x symbol x word novelty (the word that
carries the token does / does not occur in the training manifest). A pair is reported only with its calibration AUC;
pairs calibrated below 0.90 are marked INCONCLUSIVE. CPU.
Optional env PROBE_TOKENS_OUT=FILE.jsonl: also write one line per probed token of every generated record (model, role,
filename, seed, tok = phone index in phone_string(ipa), phone, p; p null = not located) for paired token-level readouts
(added for C-MERGE 2026-12-04; default outputs unchanged).
usage: ssl_probe_score.py RESULTS.json PROBE_DIR TRAIN_MANIFEST OUT.json [LANGUAGE]"""
import json, sys, glob, collections, random
from pathlib import Path
S = Path.home() / "fable-upb-staging"; sys.path[:0] = [str(S / "fable-experiments"), str(S / "fable-experiments/bin")]
import numpy as np, torch
from scipy.signal import resample_poly
from listening_pack import load_timed, locate, read_mono
from upb_iface.ipa import phone_string
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
torch.set_grad_enabled(False); torch.set_num_threads(6)
res_p, probe_dir, train_man, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]; LANG = sys.argv[5] if len(sys.argv) > 5 else "ta"
CTC = Path(sorted(glob.glob(str(Path.home() / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*")))[0])
cal = json.load(open(probe_dir / "calibration.json")); PR = {}
for key, cell in cal["pairs"].items():
    if "auc" not in cell or not cell["auc"]: continue
    want, avoid = key.split("|"); L = "L12"; z = np.load(probe_dir / f"probe_{want}_{avoid}_{L}.npz")
    PR[key] = dict(want=want, avoid=avoid, layer=int(L[1:]), mu=z["mu"], sd=z["sd"], w=z["w"], b=float(z["b"]), auc=cell["auc"][L]["heldout"])
SYM = {s: k for k, p in PR.items() for s in (p["want"], p["avoid"])}; LAYERS = sorted({p["layer"] for p in PR.values()})
_timed = load_timed(CTC); _memo = {}
def timed(x, sr):
    k = (len(x), float(x[:2000].sum()))
    if k not in _memo: _memo.clear(); _memo[k] = _timed(x, sr)
    return _memo[k]
fx = Wav2Vec2FeatureExtractor.from_pretrained(CTC); model = Wav2Vec2ForCTC.from_pretrained(CTC).eval()
train_words = {w for l in open(train_man) for r in [json.loads(l)] if r["language"] == LANG for w in r["ipa"].split()}
_LAST_IDX = []
def score(path, ipa):
    """[(symbol, word_is_novel, p_retroflex)]"""
    global _LAST_IDX
    _LAST_IDX = []
    wave, sr = read_mono(path)
    if len(wave) < 0.2 * sr: return []
    words = ipa.split(); ph_w = []
    for w in words: ph_w += [w] * len(phone_string(w))
    ph = phone_string(ipa)
    if len(ph_w) != len(ph): ph_w = [None] * len(ph)
    idx = [i for i, s in enumerate(ph) if s in SYM]
    if not idx: return []
    _LAST_IDX = idx
    x = resample_poly(wave, 16000, sr).astype("float32") if sr != 16000 else wave
    hs = model(fx(x, sampling_rate=16000, return_tensors="pt").input_values, output_hidden_states=True).hidden_states; T = hs[0].shape[1]; o = []
    for i in idx:
        _, t, how = locate(timed, wave, sr, ipa, i)
        if t is None or how != "aligned": o.append((ph[i], None, None)); continue
        f = int(round(t / 0.02))
        if not 1 <= f < T - 1: o.append((ph[i], None, None)); continue
        p = PR[SYM[ph[i]]]; v = hs[p["layer"]][0, f - 1:f + 2].mean(0).numpy(); s = float(((v - p["mu"]) / p["sd"]) @ p["w"] + p["b"])
        o.append((ph[i], None if ph_w[i] is None else ph_w[i] not in train_words, 1 / (1 + np.exp(-s))))
    return o
import os
FILT = set(json.load(open(os.environ["FILTER_FILES"]))["filenames"]) if os.environ.get("FILTER_FILES") else None
res = json.load(open(res_p))
if FILT is not None: res["records"] = [r for r in res["records"] if r["filename"] in FILT]; res["references"] = [r for r in res.get("references", []) if r["filename"] in FILT]
cells = collections.defaultdict(list); loc = collections.Counter(); seen = set()
def put(model_name, role, lst):
    for s, novel, p in lst:
        loc["located" if p is not None else "not_located"] += 1
        if p is not None:
            cells[(model_name, s, "all")].append(p)
            if novel is not None: cells[(model_name, s, "novel_word" if novel else "seen_word")].append(p)
for n, r in enumerate(res.get("references", [])):
    if r.get("language", LANG) == LANG and r["filename"] not in seen and Path(r["audio"]).exists(): seen.add(r["filename"]); put("real_speech", "", score(Path(r["audio"]), r["ipa"]))
TOKF = open(os.environ["PROBE_TOKENS_OUT"], "w", encoding="utf-8") if os.environ.get("PROBE_TOKENS_OUT") else None
for n, r in enumerate(res["records"]):
    if r.get("language", LANG) != LANG: continue
    lst = score(res_p.parent / r["file"], r["ipa"])
    put(r["model"], r["role"], lst)
    if TOKF is not None:
        for i, (s_, novel, p) in zip(_LAST_IDX, lst):
            TOKF.write(json.dumps({"model": r["model"], "role": r["role"], "filename": r["filename"], "seed": r.get("seed"), "speaker": r.get("speaker", ""),
                                   "tok": int(i), "phone": s_, "pair": SYM[s_], "member": "marked" if s_ == PR[SYM[s_]]["want"] else "plain",
                                   "novel_word": novel, "p": None if p is None else round(float(p), 5)}, ensure_ascii=False) + "\n")
    if n % 100 == 0: print(n, len(res["records"]), flush=True)
if TOKF is not None: TOKF.close()
random.seed(0)
def ci(v): b = sorted(sum(random.choices(v, k=len(v))) / len(v) for _ in range(1000)); return [round(b[25], 3), round(b[974], 3)]
o = {"schema": "upb-ssl-probe-score/1", "results": str(res_p), "probes": {k: {"layer": p["layer"], "heldout_auc": p["auc"], "status": "USABLE" if p["auc"] >= 0.90 else "INCONCLUSIVE"} for k, p in PR.items()}, "localisation": dict(loc),
     "cells": {"|".join(k): {"n": len(v), "p_retroflex": round(float(np.mean(v)), 3), "ci95": ci(v), "rate_above_half": round(float(np.mean(np.asarray(v) > 0.5)), 3)} for k, v in sorted(cells.items())}}
json.dump(o, open(out, "w"), ensure_ascii=False, indent=1)
models = sorted({k[0] for k in cells})
for key, p in PR.items():
    print(f"\n{key}  layer {p['layer']}  held-out AUC {p['auc']}  {'USABLE' if p['auc'] >= 0.9 else 'INCONCLUSIVE'}")
    for m in models:
        print("  " + m.ljust(14) + "  ".join(f"{s} {sub[:5]} {o['cells']['|'.join((m, s, sub))]['rate_above_half']:.2f} (n {o['cells']['|'.join((m, s, sub))]['n']})" for s in (p["want"], p["avoid"]) for sub in ("seen_word", "novel_word") if "|".join((m, s, sub)) in o["cells"]))
print("DONE")
