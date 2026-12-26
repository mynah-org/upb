"""M3 REAL->GEN gap: phone emission head (trained on REAL_RT latents)
applied to FREE_RUN_GEN latents (FREECAP/pt Z), labels from forced
alignment of the generated audio (oracle_v1 nat_align spans).

Retrains heads exactly as m3_phone_emission (same splits/recipes by
importing its functions? replicated minimal: same ridge, same speaker
split on RT side). GEN side: per FREECAP item, Z batch row 0, codec
frames aligned /4 from recognizer frames; labels broad(tok_orig) with
same tiling/vocab filtering as oracle analysis. Reports per-contrast
AUC on GEN vs RT test AUCs from m3_phone_v1.json (loaded for reference).

usage: m3_gap.py RT196_DIR MAN196 FREECAP_PT_DIR ORACLE_JSON OUT.json
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

RT_DIR, MAN_P, FREE_DIR, ORACLE_P, OUT = sys.argv[1:6]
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
    # --- retrain on RT exactly as m3_phone (labels recomputed identically) ---
    # To avoid re-alignment cost, labels come from a cached alignment file
    # produced by the same procedure; here we recompute via oracle-style
    # spans stored during m3_phone run? Not stored: recompute quickly is
    # expensive. Instead: load RT frames+labels from a sidecar if present,
    # else raise (sidecar built by m3_gap_prep flag env).
    sidecar = os.environ.get("M3_LABEL_SIDECAR", "")
    if not sidecar or not os.path.exists(sidecar):
        print("need M3_LABEL_SIDECAR (npz with X,y,spk from m3_phone procedure)")
        return 2
    d = np.load(sidecar, allow_pickle=True)
    X, y, spk = d["X"], d["y"], d["spk"]
    speakers = sorted(set(spk.tolist()))
    tr_spk = set(speakers[::2])
    is_tr = np.array([s in tr_spk for s in spk])
    models = {}
    for c in ("VOW", "VOWNAS", "NAS", "STOP", "FRIC", "LIQ"):
        models[c] = ridge_fit(X[is_tr].astype(np.float64),
                              (y[is_tr] == c).astype(np.float64))
    # --- GEN side from FREECAP + oracle alignment ---
    oracle = json.load(open(ORACLE_P))
    orow = {r["filename"]: r for r in oracle["rows"]}
    man = {}
    for l in open(os.path.join(FREE_DIR, "ev", "eval_manifest.jsonl")):
        if l.strip():
            r = json.loads(l)
            man[r["filename"]] = r
    traces = [json.loads(l) for l in open(os.path.join(FREE_DIR, "ev", "eos_traces.jsonl")) if l.strip()]
    npzs = sorted(glob.glob(os.path.join(FREE_DIR, "tf", "probe", "item_*.npz")))
    # vocab filter replication (same as oracle script)
    vocab_p = next(Path(p) for p in glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*/vocab.json")))
    vocab = json.loads(vocab_p.read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    from kab_probe import NEUTRAL
    Xg, yg = [], []
    used = 0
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
        Xg.append(windows(z0))
        yg.append(lab)
        used += 1
    Xg = np.concatenate(Xg).astype(np.float64)
    yg = np.concatenate(yg)
    from collections import Counter
    print("gen items", used, "frames", len(Xg), Counter(yg.tolist()))
    scores = {c: ridge_pred(models[c], Xg) for c in models}

    def pair(a, b):
        return auc_q(scores[a][yg == a], scores[a][yg == b])

    res = {"gen_items": used, "gen_frames": int(len(Xg)),
           "counts": dict(Counter(yg.tolist())),
           "aucs_gen": {"VOWNAS_vs_VOW": pair("VOWNAS", "VOW"),
                        "STOP_vs_FRIC": pair("STOP", "FRIC"),
                        "VOW_vs_STOP": pair("VOW", "STOP"),
                        "NAS_vs_VOW": pair("NAS", "VOW")}}
    print(json.dumps(res["aucs_gen"], indent=1))
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
