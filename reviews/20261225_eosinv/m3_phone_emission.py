"""M3 step-2 redo at PHONE granularity (fixed-span labels, training only).

Labels: forced alignment (pinned recognizer, collapsed ids) of REAL pt196
audio to manifest IPA -> per-phone spans -> frame broad classes:
VOW (oral vowels), VOWNAS (tilde vowels), NAS (m/ŋ/n), STOP, FRIC, AFFR,
LIQ (l/ɾ/r/ʁ), OTHER. Features: REAL_RT normalized latents windows
[z(t-1),z(t),z(t+1)] aligned to same audio (12.5 fps codec frames vs
recognizer 50 Hz frames: recognizer frame f -> codec frame f/4).
Speaker-disjoint split (even speakers train). OvR ridge, AUCs for key
contrasts: VOWNAS-vs-VOW (nasalization, the Track-C-relevant one),
STOP-vs-FRIC, VOW-vs-STOP. Gate reference: >= 0.80.

usage: m3_phone_emission.py RT196_DIR MANIFEST OUT.json
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

RT_DIR, MAN_P, OUT = sys.argv[1:4]
VOWELS = {"a", "e", "i", "o", "u", "ɐ", "ə", "ɨ", "ɯ", "ʊ", "ɪ", "ʌ", "æ", "ɒ", "ɛ", "ɔ", "ɑ"}
STOPS = {"p", "t", "k", "b", "d", "ɡ", "pʰ", "tʰ", "kʰ"}
FRICS = {"f", "v", "s", "z", "ʃ", "ʒ", "s̃", "ʃ̃", "x", "χ", "h", "ɾ̃"}
AFFR = {"tʃ", "dʒ", "ts", "dz"}
LIQ = {"l", "ɾ", "r", "ʁ", "j", "w", "ʎ", "ɲ"}
NAS = {"m", "n", "ŋ", "ɲ"}


def broad(tok):
    if "̃" in tok and tok.replace("̃", "") in VOWELS:
        return "VOWNAS"
    if tok.replace("̃", "") in VOWELS:
        return "VOW"
    if tok in NAS:
        return "NAS"
    if tok in STOPS:
        return "STOP"
    if tok in AFFR:
        return "AFFR"
    if tok in FRICS:
        return "FRIC"
    if tok in LIQ:
        return "LIQ"
    return "OTHER"


def ridge_fit(X, y, lam=10.0):
    Xm = X.mean(0); Xc = X - Xm; ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, Xm, ym


def ridge_pred(m, X):
    w, Xm, ym = m
    return ym + (X - Xm) @ w


def auc_q(pos, neg):
    if not len(pos) or not len(neg):
        return None
    s = np.concatenate([pos, neg])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    r_sorted = ranks[order].copy()
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r_sorted[i:j + 1] = r_sorted[i:j + 1].mean()
        i = j + 1
    ranks[order] = r_sorted
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    sys.path.insert(0, str(home / "stit-integration/src"))
    import numpy as np
    import soundfile as sf
    import torch
    from kab_probe import NEUTRAL, to_ids
    from scipy.signal import resample_poly
    from stit.ctc_tail import expected_phones, viterbi_states
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    man = {}
    for l in open(MAN_P):
        if l.strip():
            r = json.loads(l)
            man[r["filename"]] = r
    traces_p = os.path.join(os.path.dirname(RT_DIR.rstrip("/")), "pt196_traces.jsonl")
    traces = [json.loads(l) for l in open(traces_p) if l.strip()]
    npzs = sorted(glob.glob(os.path.join(RT_DIR, "item_*.npz")))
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

    X_all, y_all, spk_all = [], [], []
    item_meta = []  # (start, end, filename, toks_orig) per used item
    frame_cursor = 0
    used = 0
    for i, p in enumerate(npzs):
        if i >= len(traces):
            break
        fn = traces[i].get("filename")
        row = man.get(fn)
        if row is None:
            continue
        toks = [t for w in (row.get("ipa") or "").split() for t in expected_phones(w)]
        toks_a = [t.replace("̃", "") for t in toks]
        keep = [j for j, t in enumerate(toks_a)
                if t in voc or t.replace("ː", "") in NEUTRAL]
        toks_f = [toks_a[j] for j in keep]
        toks_orig = [toks[j] for j in keep]
        ids, _, _ = to_ids(toks_f, voc, neutral=True)
        if ids is None or len(ids) < 3:
            continue
        x = read16(row["audio"])
        lp = torch.log_softmax(model(fx(x, sampling_rate=16000, return_tensors="pt").input_values).logits[0].float(), -1).numpy()
        vit = viterbi_states(lp, ids, blank)
        if vit is None:
            continue
        z = np.load(p)["Z_rt"].astype(np.float32)
        T = len(z)
        lab = np.full(T, "OTHER", dtype=object)
        for idx, tok in enumerate(toks_orig):
            frames = [t for t, s in enumerate(vit) if s == idx]
            if not frames:
                continue
            cf0 = int(frames[0] / 4)
            cf1 = int(frames[-1] / 4)
            # erode 1 codec frame at edges when span allows
            if cf1 - cf0 >= 3:
                cf0 += 1
                cf1 -= 1
            lab[cf0:cf1 + 1] = broad(tok)
        F = np.zeros((T, 96), dtype=np.float32)
        if T >= 3:
            F[1:-1] = np.concatenate([z[:-2], z[1:-1], z[2:]], axis=1)
            F[0] = np.concatenate([z[0], z[0], z[1]], axis=0)
            F[-1] = np.concatenate([z[-2], z[-1], z[-1]], axis=0)
        X_all.append(F)
        y_all.append(lab)
        spk_all.extend([str(row.get("speaker"))] * T)
        item_meta.append((frame_cursor, frame_cursor + T, str(fn),
                          list(toks_orig)))
        frame_cursor += T
        used += 1
        if used % 40 == 0:
            print("items", used, flush=True)
    X = np.concatenate(X_all).astype(np.float64)
    y = np.concatenate(y_all)
    spk = np.array(spk_all)
    speakers = sorted(set(spk.tolist()))
    tr_spk = set(speakers[::2])
    is_tr = np.array([s in tr_spk for s in spk])
    from collections import Counter
    print("items", used, "frames", len(X), Counter(y.tolist()))
    res = {"items": used, "frames": int(len(X)), "n_speakers": len(speakers),
           "counts": dict(Counter(y.tolist()))}
    Xtr, Xte = X[is_tr], X[~is_tr]
    ytr, yte = y[is_tr], y[~is_tr]
    scores = {}
    for c in ("VOW", "VOWNAS", "NAS", "STOP", "FRIC", "AFFR", "LIQ"):
        m = ridge_fit(Xtr, (ytr == c).astype(np.float64))
        scores[c] = ridge_pred(m, Xte)

    def pair(a, b):
        return auc_q(scores[a][yte == a], scores[a][yte == b])

    res["aucs"] = {
        "VOWNAS_vs_VOW": pair("VOWNAS", "VOW"),
        "VOW_vs_VOWNAS": pair("VOW", "VOWNAS"),
        "STOP_vs_FRIC": pair("STOP", "FRIC"),
        "FRIC_vs_STOP": pair("FRIC", "STOP"),
        "VOW_vs_STOP": pair("VOW", "STOP"),
        "NAS_vs_VOW": pair("NAS", "VOW"),
    }
    print(json.dumps(res["aucs"], indent=1))
    np.savez(OUT.replace(".json", "_labels.npz"), X=X.astype(np.float32),
             y=y, spk=spk,
             item_meta=np.array(item_meta, dtype=object))
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
