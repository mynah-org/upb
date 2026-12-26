"""M3 step 1: emission heads trained on GENERATED latents (FREECAP Z).

Labels from oracle_v1 forced-alignment spans on generated audio (same
tiling as m3_gap). Split: speaker-disjoint if the ev manifest carries
speaker/voice, else item-hash split (recorded in output, weaker).
Reports per-contrast AUC on held-out GEN items. Comparison point:
m3_gap_v1.json (RT-trained heads on GEN: collapse below chance).

usage: m3_gen_train.py FREECAP_PT_DIR ORACLE_JSON OUT.json
"""
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

FREE_DIR, ORACLE_P, OUT = sys.argv[1:4]
VOWELS = {"a", "e", "i", "o", "u", "ɐ", "ə", "ɨ", "ɯ", "ʊ", "ɪ", "ʌ", "æ", "ɒ", "ɛ", "ɔ", "ɑ"}
STOPS = {"p", "t", "k", "b", "d", "ɡ", "pʰ", "tʰ", "kʰ"}
FRICS = {"f", "v", "s", "z", "ʃ", "ʒ", "x", "χ", "h", "ɾ̃"}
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
    Xm = X.mean(0)
    Xc = X - Xm
    ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]),
                        Xc.T @ (y - ym))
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
    rs = ranks[order].copy()
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            rs[i:j + 1] = rs[i:j + 1].mean()
        i = j + 1
    ranks[order] = rs
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def windows(z):
    T = len(z)
    F = np.zeros((T, 96), dtype=np.float32)
    if T >= 3:
        F[1:-1] = np.concatenate([z[:-2], z[1:-1], z[2:]], axis=1)
        F[0] = np.concatenate([z[0], z[0], z[1]], axis=0)
        F[-1] = np.concatenate([z[-2], z[-1], z[-1]], axis=0)
    return F


def main():
    home = Path.home()
    sys.path.insert(0, str(home / "stit-integration/src"))
    from stit.ctc_tail import expected_phones
    oracle = json.load(open(ORACLE_P))
    orow = {r["filename"]: r for r in oracle["rows"]}
    man = {}
    for l in open(os.path.join(FREE_DIR, "ev", "eval_manifest.jsonl")):
        if l.strip():
            r = json.loads(l)
            man[r["filename"]] = r
    traces = [json.loads(l) for l in open(os.path.join(FREE_DIR, "ev", "eos_traces.jsonl")) if l.strip()]
    npzs = sorted(glob.glob(os.path.join(FREE_DIR, "tf", "probe", "item_*.npz")))
    vocab_p = next(Path(p) for p in glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*/vocab.json")))
    vocab = json.loads(vocab_p.read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    from kab_probe import NEUTRAL

    X_items, y_items, keys = [], [], []
    for i, p in enumerate(npzs):
        if i >= len(traces):
            break
        fn = traces[i].get("filename")
        o = orow.get(fn)
        if o is None or not o.get("nat_align"):
            continue
        ends = o["nat_align"]["end_frame_by_phone"]
        row = man.get(fn)
        if row is None:
            continue
        toks = [t for w in (row.get("ipa") or "").split() for t in expected_phones(w)]
        toks_a = [t.replace("̃", "") for t in toks]
        keep = [j for j, t in enumerate(toks_a) if t in voc or t.replace("ː", "") in NEUTRAL]
        toks_orig = [toks[j] for j in keep]
        dz = np.load(p)
        if "Z" not in dz.files:
            continue
        Z = dz["Z"].astype(np.float32)
        z0 = Z[:, 0, :] if Z.ndim == 3 else Z
        T = len(z0)
        lab = np.full(T, "OTHER", dtype=object)
        prev_end = -1
        for idx_s, fend in ends.items():
            idx = int(idx_s)
            if idx >= len(toks_orig):
                continue
            cf0 = int((prev_end + 1) / 4)
            cf1 = int(int(fend) / 4)
            if cf1 - cf0 >= 3:
                cf0 += 1
                cf1 -= 1
            if cf1 >= cf0:
                lab[max(0, cf0):min(T, cf1 + 1)] = broad(toks_orig[idx])
            prev_end = int(fend)
        key = row.get("speaker") or row.get("voice") or row.get("prompt_speaker") or fn
        X_items.append(windows(z0))
        y_items.append(lab)
        keys.append(str(key))

    split_kind = "key" if (man[next(iter(man))].get("speaker") or man[next(iter(man))].get("voice")) else "item-hash"
    uniq = sorted(set(keys))
    if split_kind == "key" and len(uniq) >= 4:
        tr_keys = set(uniq[::2])
        mode = "speaker/voice-disjoint"
    else:
        tr_keys = None
        mode = "item-hash split (no speaker field; weaker)"
    Xtr_l, ytr_l, Xte_l, yte_l = [], [], [], []
    for ii, (Xi, yi) in enumerate(zip(X_items, y_items)):
        is_tr = (keys[ii] in tr_keys) if tr_keys else (ii % 2 == 0)
        (Xtr_l if is_tr else Xte_l).append(Xi)
        (ytr_l if is_tr else yte_l).append(yi)
    Xtr = np.concatenate(Xtr_l).astype(np.float64)
    ytr = np.concatenate(ytr_l)
    Xte = np.concatenate(Xte_l).astype(np.float64)
    yte = np.concatenate(yte_l)
    print("mode", mode, "train frames", len(Xtr), "test frames", len(Xte))
    print("test counts", Counter(yte.tolist()))
    scores = {}
    for c in ("VOW", "VOWNAS", "NAS", "STOP", "FRIC", "LIQ"):
        m = ridge_fit(Xtr, (ytr == c).astype(np.float64))
        scores[c] = ridge_pred(m, Xte)

    def pair(a, b):
        return auc_q(scores[a][yte == a], scores[a][yte == b])

    res = {"split_mode": mode, "n_items": len(X_items),
           "train_frames": int(len(Xtr)), "test_frames": int(len(Xte)),
           "test_counts": dict(Counter(yte.tolist())),
           "aucs_gen_trained": {"VOWNAS_vs_VOW": pair("VOWNAS", "VOW"),
                                "STOP_vs_FRIC": pair("STOP", "FRIC"),
                                "VOW_vs_STOP": pair("VOW", "STOP"),
                                "NAS_vs_VOW": pair("NAS", "VOW")}}
    print(json.dumps(res["aucs_gen_trained"], indent=1))
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
