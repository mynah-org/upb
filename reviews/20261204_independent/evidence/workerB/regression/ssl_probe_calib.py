"""Calibration of a stronger acoustic probe for phone contrasts the recogniser cannot label (Tamil retroflexes).
Features: hidden states of the wav2vec2 phone recogniser at several layers, averaged over +-1 frame (60 ms) around the
recogniser-timed position (the recogniser output is used for timing only). Linear discriminant fitted on REAL speech of the
training speakers, AUC on REAL speech of held-out speakers. Baseline: the band-energy probe of acoustic_contrast.py.
CPU. usage: ssl_probe_calib.py TRAIN.jsonl EVAL.jsonl OUT_DIR MAX_TRAIN_UTTS"""
import json, sys, random
from pathlib import Path
S = Path.home() / "fable-upb-staging"; sys.path[:0] = [str(S / "fable-experiments"), str(S / "fable-experiments/bin")]
import numpy as np, torch
from scipy.signal import resample_poly
from listening_pack import load_timed, locate, read_mono
from acoustic_contrast import band_features, auc
from upb_iface.ipa import phone_string
import glob
torch.set_grad_enabled(False); torch.set_num_threads(6)
CTC = Path(sorted(glob.glob(str(Path.home() / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*")))[0])
tr, ev, out, mx = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
PAIRS = [("ɭ", "l"), ("ʈ", "t"), ("ɖ", "d"), ("ɳ", "n"), ("ɻ", "r")]; LAYERS = [3, 6, 9, 12, 15, 18, 21, 24]
_timed = load_timed(CTC); _memo = {}
def timed(x, sr):
    k = (len(x), float(x[:2000].sum()))
    if k not in _memo: _memo.clear(); _memo[k] = _timed(x, sr)
    return _memo[k]
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
fx = Wav2Vec2FeatureExtractor.from_pretrained(CTC); model = Wav2Vec2ForCTC.from_pretrained(CTC).eval()
SYM = {s for p in PAIRS for s in p}
def utt(r):
    """[(symbol, index, {layer: vec}, band)] for every occurrence of a probed symbol"""
    wave, sr = read_mono(Path(r["audio"])); ph = phone_string(r["ipa"]); idx = [i for i, s in enumerate(ph) if s in SYM]
    if not idx: return []
    x = resample_poly(wave, 16000, sr).astype("float32") if sr != 16000 else wave
    hs = model(fx(x, sampling_rate=16000, return_tensors="pt").input_values, output_hidden_states=True).hidden_states
    res = []
    for i in idx:
        _, t, how = locate(timed, wave, sr, r["ipa"], i)
        if t is None or how != "aligned": continue
        f = int(round(t / 0.02)); T = hs[0].shape[1]
        if not 1 <= f < T - 1: continue
        res.append((ph[i], i, {L: hs[L][0, f - 1:f + 2].mean(0).numpy() for L in LAYERS}, band_features(wave, sr, t, 0.08)))
    return res
def load(path, limit, tag):
    rows = [json.loads(l) for l in open(path)]; random.Random(0).shuffle(rows); rows = rows[:limit]; D = []
    for n, r in enumerate(rows):
        try: D += [(r["speaker"], r["filename"], *o) for o in utt(r)]
        except Exception as e: print("skip", r["filename"], repr(e)[:80])
        if n % 50 == 0: print(tag, n, len(rows), len(D), flush=True)
    return D
A, B = load(tr, mx, "train"), load(ev, 10**9, "eval")
def lda(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd; m1, m0 = Z[y == 1].mean(0), Z[y == 0].mean(0)
    Sw = (np.cov(Z[y == 1].T) * (y == 1).sum() + np.cov(Z[y == 0].T) * (y == 0).sum()) / len(y) + lam * np.eye(Z.shape[1])
    w = np.linalg.solve(Sw, m1 - m0); b = -0.5 * float(w @ (m1 + m0)); return mu, sd, w, b
res = {"schema": "upb-ssl-probe-calibration/1", "recogniser": CTC.parent.parent.name, "train_utts": mx, "pairs": {}}
for want, avoid in PAIRS:
    a = [d for d in A if d[2] in (want, avoid)]; b = [d for d in B if d[2] in (want, avoid)]
    ya, yb = np.array([d[2] == want for d in a]), np.array([d[2] == want for d in b]); cell = {"n_train": [int(ya.sum()), int((~ya).sum())], "n_eval": [int(yb.sum()), int((~yb).sum())], "eval_speakers": len({d[0] for d in b}), "auc": {}}
    if min(cell["n_train"]) < 20 or min(cell["n_eval"]) < 8: cell["status"] = "INCONCLUSIVE: too few tokens"; res["pairs"][want + "|" + avoid] = cell; continue
    for name, get, lam in [("band", lambda d: d[5], 0.3)] + [(f"L{L}", (lambda d, L=L: d[4][L]), 1.0) for L in LAYERS]:
        ka = [i for i, d in enumerate(a) if get(d) is not None]; kb = [i for i, d in enumerate(b) if get(d) is not None]
        Xa, Xb = np.stack([get(a[i]) for i in ka]), np.stack([get(b[i]) for i in kb]); mu, sd, w, bb = lda(Xa, ya[ka], lam)
        sa, sb = ((Xa - mu) / sd) @ w, ((Xb - mu) / sd) @ w
        per_spk = [auc(sb[[j for j, i in enumerate(kb) if b[i][0] == s and yb[i]]], sb[[j for j, i in enumerate(kb) if b[i][0] == s and not yb[i]]]) for s in sorted({d[0] for d in b}) if sum(1 for i in kb if b[i][0] == s and yb[i]) >= 3 and sum(1 for i in kb if b[i][0] == s and not yb[i]) >= 3]
        cell["auc"][name] = {"train": round(auc(sa[ya[ka]], sa[~ya[ka]]), 3), "heldout": round(auc(sb[yb[kb]], sb[~yb[kb]]), 3), "heldout_min_speaker": round(min(per_spk), 3) if per_spk else None, "n_speakers_scored": len(per_spk)}
        if name != "band": np.savez(out / f"probe_{want}_{avoid}_{name}.npz", mu=mu, sd=sd, w=w, b=bb)
    res["pairs"][want + "|" + avoid] = cell; print(want, avoid, cell["n_train"], cell["n_eval"], {k: v["heldout"] for k, v in cell["auc"].items()}, flush=True)
json.dump(res, open(out / "calibration.json", "w"), ensure_ascii=False, indent=1); print("DONE")
