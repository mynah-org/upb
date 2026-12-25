"""M3 step-2 feasibility: broad-class emission probe on REAL_MIMI_RT latents.

Word-granular labels from anchor_words_shifted_v3 (valid pt rows): frame ->
NASAL if inside a nasal-context word (deterministic orthographic regex:
ão/õe/ãe + am/an/em/en/im/in/om/on/um/un codas), ORAL if inside another
word, SIL if outside all words. Span edges eroded by 1 frame (80 ms) to
avoid boundary contamination. Features [z_{t-1}, z_t, z_{t+1}] (96-d) from
normalized Mimi latents (REAL_RT captures). One-vs-rest ridge (closed form),
speaker-disjoint split (even-index speakers train, screen_a convention).
Reports held-out frame AUCs: NASAL-vs-ORAL (the M3-relevant contrast),
SIL-vs-speech, per-class OvR. Gate reference (BD_PREREG M3): AUC >= 0.80.

Also applies the trained head to FREECAP/pt generated Z (batch row 0) and
reports posterior means (no labels on eval100 — sanity only, no gap claim).

Assumption recorded: v3 word times are target-window seconds (post-shift);
rows whose last word end exceeds manifest duration + 0.5 s are dropped.

usage: m3_emission.py RT_DIR MANIFEST TRACES WORDS_V3 FREECAP_PT_DIR OUT.json
"""
import glob
import json
import os
import re
import sys

import numpy as np

RT_DIR, MAN_P, TRACES_P, WORDS_P, FREE_DIR, OUT = sys.argv[1:7]
FPS = 12.5
NASAL_RE = re.compile(r"(ão|õe|ãe|am|an|em|en|im|in|om|on|um|un)(?![a-záéíóúâêôãõç])", re.I)
# word-final coda or diphthong; internal 'am' in "amigo" must not count:
# regex above requires non-letter after; "amigo" has vowel after 'am' -> ok.

man = {}
for l in open(MAN_P):
    if l.strip():
        r = json.loads(l)
        if r.get("filename"):
            man[r["filename"]] = r
words_by_fn = {}
for l in open(WORDS_P):
    if l.strip():
        r = json.loads(l)
        if r.get("language") == "pt" and r.get("valid") and r.get("words"):
            words_by_fn[r["filename"]] = r["words"]

traces = [json.loads(l) for l in open(TRACES_P) if l.strip()]
npzs = sorted(glob.glob(os.path.join(RT_DIR, "item_*.npz")))
print(f"rt items={len(npzs)} traces={len(traces)} words_valid_pt={len(words_by_fn)}")

CLASSES = ["SIL", "ORAL", "NASAL"]


def frame_labels(T, words):
    lab = np.full(T, CLASSES.index("SIL"), dtype=int)
    spans = []
    for w in words:
        a = int(round(w["start"] * FPS)) + 1
        b = int(round(w["end"] * FPS)) - 1
        if b <= a:
            continue
        cls = "NASAL" if NASAL_RE.search(w["word"].lower()) else "ORAL"
        spans.append((a, b, CLASSES.index(cls)))
    for a, b, c in spans:
        lab[max(0, a):min(T, b)] = c
    return lab


X_all, y_all, spk_all = [], [], []
used = dropped = 0
for i, p in enumerate(npzs):
    if i >= len(traces):
        break
    fn = traces[i].get("filename")
    if fn not in words_by_fn or fn not in man:
        continue
    dur = man[fn].get("duration")
    words = words_by_fn[fn]
    if dur and words[-1]["end"] > float(dur) + 0.5:
        dropped += 1
        continue
    z = np.load(p)["Z_rt"].astype(np.float32)
    T = len(z)
    lab = frame_labels(T, words)
    feats = np.zeros((T, 96), dtype=np.float32)
    feats[1:-1] = np.concatenate([z[:-2], z[1:-1], z[2:]], axis=1)
    feats[0] = np.concatenate([z[0], z[0], z[1]], axis=0) if T > 1 else 0
    feats[-1] = np.concatenate([z[-2], z[-1], z[-1]], axis=0) if T > 1 else 0
    X_all.append(feats)
    y_all.append(lab)
    spk_all.extend([str(man[fn].get("speaker"))] * T)
    used += 1
print(f"items used={used} dropped_window={dropped}")
X = np.concatenate(X_all)
y = np.concatenate(y_all)
spk = np.array(spk_all)
speakers = sorted(set(spk.tolist()))
tr_spk = set(speakers[::2])
is_tr = np.array([s in tr_spk for s in spk])
counts = {c: int((y == i).sum()) for i, c in enumerate(CLASSES)}
print("frame counts:", counts, "speakers:", len(speakers),
      "train frames:", int(is_tr.sum()), "test frames:", int((~is_tr).sum()))


def ridge_fit(Xt, yt, lam=10.0):
    Xm = Xt.mean(0); Xc = Xt - Xm; ym = yt.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xt.shape[1]), Xc.T @ (yt - ym))
    return w, Xm, ym


def ridge_pred(m, Xq):
    w, Xm, ym = m
    return ym + (Xq - Xm) @ w


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    # average ranks for ties (approx via sorted unique handling skipped: scores continuous)
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


Xtr, Xte = X[is_tr], X[~is_tr]
ytr, yte = y[is_tr], y[~is_tr]
models = {}
scores_te = {}
for ci, cname in enumerate(CLASSES):
    m = ridge_fit(Xtr, (ytr == ci).astype(np.float64))
    models[cname] = m
    scores_te[cname] = ridge_pred(m, Xte)

def auc_pair(a, b):
    return auc(scores_te[a][yte == CLASSES.index(a)],
               scores_te[a][yte == CLASSES.index(b)])

res = {
    "items_used": used, "dropped_window": dropped,
    "frame_counts": counts, "n_speakers": len(speakers),
    "heldout": {
        "NASAL_vs_ORAL": auc_pair("NASAL", "ORAL"),
        "SIL_vs_ORAL": auc_pair("SIL", "ORAL"),
        "SIL_vs_NASAL": auc_pair("SIL", "NASAL"),
        "ORAL_vs_NASAL": auc_pair("ORAL", "NASAL"),
    },
    "gate_AUC_ge_0.80_NASAL_vs_ORAL": None,
}
res["gate_AUC_ge_0.80_NASAL_vs_ORAL"] = bool(
    res["heldout"]["NASAL_vs_ORAL"] and res["heldout"]["NASAL_vs_ORAL"] >= 0.80)
print(json.dumps(res["heldout"], indent=1), "GATE:", res["gate_AUC_ge_0.80_NASAL_vs_ORAL"])

# apply to FREECAP generated Z (sanity posteriors only)
free_p = sorted(glob.glob(os.path.join(FREE_DIR, "tf", "probe", "item_*.npz")))
post = {c: [] for c in CLASSES}
for p in free_p[:100]:
    d = np.load(p)
    if "Z" not in d.files:
        continue
    Z = d["Z"].astype(np.float32)
    z0 = Z[:, 0, :] if Z.ndim == 3 else Z
    T = len(z0)
    if T < 3:
        continue
    feats = np.zeros((T, 96), dtype=np.float32)
    feats[1:-1] = np.concatenate([z0[:-2], z0[1:-1], z0[2:]], axis=1)
    feats[0] = np.concatenate([z0[0], z0[0], z0[1]], axis=0)
    feats[-1] = np.concatenate([z0[-2], z0[-1], z0[-1]], axis=0)
    for c in CLASSES:
        post[c].append(float(ridge_pred(models[c], feats).mean()))
res["freecap_generated_posterior_means"] = {
    c: (float(np.mean(v)) if v else None) for c, v in post.items()}
res["freecap_n"] = len(post["SIL"])
print("freecap posterior means:", res["freecap_generated_posterior_means"])
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1)
print("WROTE", OUT)
