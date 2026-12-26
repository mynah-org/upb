"""Replay-stop false-alarm leg: frozen ka probes on PT/DE generations.

Trains the same per-place domain probes as ka_readout.py (identical
token files, splits, threshold rule), then scores plain/aspirated/
voiced stop tokens in a generation ev-dir (results.json records;
expected_phones tokenisation; phone-index Viterbi; h16 span-mean
features). Reports per-place FA rates (fraction scored ejective) for
PLAIN and ASP tokens with Wilson CIs and alignment coverage.

usage: ka_replay_fa.py RT_TOK REAL_TOK TTSPT_TOK EV_DIR OUT.json
"""
import glob
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

RT_P, REAL_P, TTSPT_P, EV_DIR, OUT = sys.argv[1:6]
PRIMARY = {"intervocalic", "initial"}
PLACE_OF = {"p": "lab", "pʰ": "lab", "b": "lab", "pʼ": "lab",
            "t": "cor", "tʰ": "cor", "d": "cor", "tʼ": "cor",
            "k": "vel", "kʰ": "vel", "ɡ": "vel", "kʼ": "vel"}
CLS_OF = {"p": "PLAIN", "t": "PLAIN", "k": "PLAIN",
          "pʰ": "ASP", "tʰ": "ASP", "kʰ": "ASP",
          "b": "VOI", "d": "VOI", "ɡ": "VOI",
          "pʼ": "EJ", "tʼ": "EJ", "kʼ": "EJ"}


def part(fn):
    return int(hashlib.sha256(fn.encode()).hexdigest(), 16) % 3


def ridge_fit(X, y, lam=10.0):
    Xm = X.mean(0)
    Xc = X - Xm
    ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]),
                        Xc.T @ (y - ym))
    return w, Xm, ym


def ridge_pred(m, X):
    w, Xm, ym = m
    return ym + (X - Xm) @ w


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def main():
    import numpy as np
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    sys.path.insert(0, str(home / "stit-integration/src"))
    import soundfile as sf
    import torch
    from kab_probe import NEUTRAL, to_ids
    from scipy.signal import resample_poly
    from stit.ctc_tail import expected_phones, viterbi_states
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)

    def load(p):
        return [json.loads(l) for l in open(p) if l.strip()]

    rt, real, tts_pt = load(RT_P), load(REAL_P), load(TTSPT_P)

    def rt_sub(rows, cls, place, split):
        return [r for r in rows if r["source"] == "ka" and r["cls"] == cls
                and r["place"] == place and r["ctx"] in PRIMARY
                and part(r["filename"]) == split]

    def tts_sub(place, split):
        return [r for r in tts_pt if r["place"] == place and r["ctx"] in PRIMARY
                and part(r["filename"]) == split]

    probes = {}
    for place in ["lab", "cor", "vel"]:
        pool_real = (place == "vel")
        tr_p = rt_sub(rt + real if pool_real else rt, "EJ", place, 0)
        tr_n = []
        for src_rows, c in ((rt, "ASP"), (rt, "VOI")):
            sub = rt_sub(src_rows, c, place, 0)
            sub.sort(key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
            tr_n.extend(sub[:2 * len(tr_p)])
        sub = tts_sub(place, 0)
        sub.sort(key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
        tr_n.extend(sub[:2 * len(tr_p)])
        Xtr = np.array([np.array(r["h16"], dtype=np.float64) for r in tr_p + tr_n])
        ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n))
        m = ridge_fit(Xtr, ytr)
        dv_p = rt_sub(rt + real if pool_real else rt, "EJ", place, 1)
        dv_a = rt_sub(rt, "ASP", place, 1)
        dv_t = tts_sub(place, 1)
        s_p = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in dv_p]))
        s_a = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in dv_a]))
        s_t = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in dv_t])) if dv_t else np.array([])
        best_t, best_rec = None, -1.0
        for t in np.quantile(s_p, np.linspace(0.02, 0.995, 80)):
            if len(s_a) and float((s_a >= t).mean()) > 0.05:
                continue
            if len(s_t) and float((s_t >= t).mean()) > 0.10:
                continue
            rec = float((s_p >= t).mean())
            if rec > best_rec:
                best_rec, best_t = rec, float(t)
        probes[place] = (m, best_t if best_t is not None else float(np.quantile(s_p, 0.99)))
        print(place, "thr", round(probes[place][1], 4), "dev recall", round(best_rec, 3), flush=True)

    ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(str(ctc))
    model = Wav2Vec2ForCTC.from_pretrained(str(ctc)).eval()

    def read16(path):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        return x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")

    resj = json.load(open(os.path.join(EV_DIR, "results.json")))
    recs = resj.get("records", [])
    VOW = {"a", "e", "i", "o", "u", "ɐ", "ə", "ɨ", "ɯ", "ʊ", "ɪ", "ʌ", "æ", "ɒ", "ɛ", "ɔ", "ɑ"}
    scored = []
    n_aligned = 0
    for r in recs:
        wavp = os.path.join(EV_DIR, r.get("wav_file", ""))
        if not os.path.exists(wavp):
            continue
        toks = [t for w in (r.get("ipa") or "").split() for t in expected_phones(w)]
        toks_a = [t.replace("̃", "") for t in toks]
        keep = [j for j, t in enumerate(toks_a)
                if t in voc or t.replace("ː", "") in NEUTRAL]
        toks_f = [toks_a[j] for j in keep]
        ids, _, _ = to_ids(toks_f, voc, neutral=True)
        if ids is None or len(ids) < 3:
            continue
        x = read16(wavp)
        with torch.no_grad():
            out_m = model(fx(x, sampling_rate=16000, return_tensors="pt").input_values,
                          output_hidden_states=True)
        lp = torch.log_softmax(out_m.logits[0].float(), -1).numpy()
        hid = out_m.hidden_states[16][0].float().numpy()
        vit = viterbi_states(lp, ids, blank)
        if vit is None:
            continue
        n_aligned += 1
        for idx, tok in enumerate(toks_f):
            if tok not in PLACE_OF:
                continue
            prev_t = toks_f[idx - 1] if idx > 0 else "|"
            next_t = toks_f[idx + 1] if idx + 1 < len(toks_f) else "|"
            ctx = ("intervocalic" if prev_t in VOW and next_t in VOW
                   else "initial" if prev_t == "|" and next_t in VOW else "other")
            if ctx not in PRIMARY:
                continue
            frames = [t for t, s in enumerate(vit) if s == idx]
            if not frames:
                continue
            lo, hi = max(0, frames[0] - 1), min(len(hid), frames[-1] + 2)
            feat = hid[lo:hi].mean(0)
            place = PLACE_OF[tok]
            m, thr = probes[place]
            s = float(ridge_pred(m, feat[None].astype(np.float64))[0])
            scored.append((place, CLS_OF[tok], s, thr))
    out = {"ev_dir": EV_DIR, "n_records": len(recs),
           "n_aligned": n_aligned,
           "coverage": n_aligned / max(len(recs), 1)}
    for place in ["lab", "cor", "vel"]:
        cell = {}
        for cls in ("PLAIN", "ASP", "VOI", "EJ"):
            ss = [s for (p_, c_, s, t_) in scored if p_ == place and c_ == cls]
            thr = probes[place][1]
            k = sum(1 for s in ss if s >= thr)
            cell[cls] = {"n": len(ss), "rate": (k / len(ss)) if ss else None,
                         "wilson95": wilson(k, len(ss)),
                         "score_median": float(np.median(ss)) if ss else None}
        out[place] = cell
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
