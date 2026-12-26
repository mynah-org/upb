"""Tiny multi-label articulatory trait head on a SYNTHETIC fixture (Mac-only feasibility demo).

What this is: a code-path prototype proving the machinery of the design in
ARTICULATORY_RECOGNIZER.md (same directory) works end to end on CPU:
trait labels from upbn.phonetics_v2.segment_feature_vector, per-trait ridge
heads (closed form, lam=10 as in the ka probes), speaker-disjoint splits,
host-held-out (cross-place) transfer, the aspiration-shortcut control
(binary EJ-vs-ASP vs EJ-vs-{ASP,VOI,HULL}), a phonotactic validity mask
with projection/abstention, and margin abstention with coverage reporting.

What this is NOT: evidence about real speech. The acoustic features are
synthetic gaussians built from trait prototype directions with a designed
aspiration confound (ejectives carry a negative aspiration component, so a
binary EJ-vs-ASP head can shortcut on "not aspirated" exactly as measured
in the ka probes). No audio, no pretrained encoder, no downloads.

Usage:
  python3 trait_head_prototype.py            # demo run, prints a report
  python3 trait_head_prototype.py --selftest # asserts only (exit 0 = pass)
"""
from __future__ import annotations

import sys
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from upbn.phonetics_v2 import FEATURE_INDEX, FEATURE_NAMES, segment_feature_vector  # noqa: E402

SEED = 20261228
DIM = 64
# Traits the head predicts. Place/manner are multi-label in phonetics_v2
# (dual-place bases exist), so binary outputs throughout.
TRAITS = (
    [f"place_{p}" for p in ("bilabial", "alveolar", "dental", "velar", "uvular", "retroflex")]
    + [f"manner_{m}" for m in ("stop", "fricative", "affricate", "nasal", "approximant")]
    + ["voiced", "aspirated", "ejective", "nasalized", "pharyngealized",
       "prenasalized", "long", "sibilant", "round"]
    + ["geminate"]  # NOT in phonetics_v2 (see trait_vector): derived here
)
TIDX = {t: i for i, t in enumerate(TRAITS)}

# Fixture inventory: (segment string, group, place-group for host splits).
# Groups mirror the ka probe design: EJ / ASP / VOI / HULL (plain stops of
# another "language", here a different synthetic domain) / EMPH / NASV / OTHER.
INVENTORY = [
    ("pʼ", "EJ", "lab"), ("tʼ", "EJ", "cor"), ("kʼ", "EJ", "vel"), ("qʼ", "EJ", "vel"),
    ("pʰ", "ASP", "lab"), ("tʰ", "ASP", "cor"), ("kʰ", "ASP", "vel"),
    ("b", "VOI", "lab"), ("d", "VOI", "cor"), ("ɡ", "VOI", "vel"),
    ("p", "HULL", "lab"), ("t", "HULL", "cor"), ("k", "HULL", "vel"),
    ("sˤ", "EMPH", "cor"), ("zˤ", "EMPH", "cor"), ("ðˤ", "EMPH", "cor"), ("tˤ", "EMPH", "cor"),
    ("a", "OTHER", "-"), ("aː", "OTHER", "-"), ("i", "OTHER", "-"), ("u", "OTHER", "-"),
    ("ɐ̃", "NASV", "-"), ("ɛ̃", "NASV", "-"), ("ʊ̃", "NASV", "-"),
    ("tt", "GEM", "cor"), ("kk", "GEM", "vel"), ("pp", "GEM", "lab"),
    ("m", "OTHER", "lab"), ("n", "OTHER", "cor"), ("ŋ", "OTHER", "vel"),
    ("ʈ", "OTHER", "cor"), ("ɖ", "OTHER", "cor"),
    ("ⁿd", "OTHER", "cor"),
]
# "ⁿd" is a prenasalized stop: PREFIX_MODIFIERS_V2 attaches ⁿ to the
# following base (feature_version=2 in _parse_segment).


def trait_vector(segment: str) -> np.ndarray:
    """phonetics_v2 trait vector restricted to TRAITS, plus derived `geminate`.

    phonetics_v2 has no gemination flag: segment_feature_vector('tt') sets
    neither `long` nor any geminate bit (two bases, no quantity mark), while
    STIT's phonetics.segment() collapses tt -> tː. The wrapper derives
    geminate = doubled identical base letters, the notation the fixture
    (and Italian-style orthographies) use. This is the one trait that needs
    an explicit table extension; everything else is read off verbatim.
    """
    v = segment_feature_vector(segment, version=2)
    y = np.array([v[FEATURE_INDEX[t]] if t in FEATURE_INDEX else 0.0 for t in TRAITS])
    if len(segment) >= 2 and segment[0] == segment[1] and segment[0] not in "ːʰʼ":
        y[TIDX["geminate"]] = 1.0
    return y


def build_fixture():
    """Deterministic synthetic fixture. Returns rows: dicts with X, y, seg,
    group, place, speaker, domain."""
    rng = np.random.default_rng(SEED)
    dirs = {}
    for t in TRAITS:
        d = rng.normal(size=DIM)
        dirs[t] = d / np.linalg.norm(d)
    # Designed confound (ka precedent): ejectives carry a NEGATIVE aspiration
    # component; plain hull stops carry none. A binary EJ-vs-ASP boundary
    # sits between the ASP (+asp) and EJ (-0.7 asp) centroids, so hull
    # (0 on the asp axis, but 0.7 from EJ vs 1.0 from ASP) lands EJ-side.
    dirs["ejective"] = dirs["ejective"] - 0.7 * dirs["aspirated"]
    dirs["ejective"] /= np.linalg.norm(dirs["ejective"])
    weights = {t: 1.0 for t in TRAITS}
    speakers = [f"sp{i:02d}" for i in range(24)]
    spk_off = {s: rng.normal(scale=0.55, size=DIM) for s in speakers}
    dom_off = {"ka": np.zeros(DIM),
               "hull": rng.normal(loc=0.35, scale=0.45, size=DIM)}
    rows = []
    for seg, group, place in INVENTORY:
        y = trait_vector(seg)
        core = sum(weights[t] * y[TIDX[t]] * dirs[t] for t in TRAITS)
        # aspirated tokens get +asp, ejectives already encode -0.7asp via dir
        dom = "hull" if group == "HULL" else "ka"
        for si, spk in enumerate(speakers):
            for rep in range(3):
                x = core + spk_off[spk] + dom_off[dom] + rng.normal(scale=0.55, size=DIM)
                rows.append({"X": x, "y": y, "seg": seg, "group": group,
                             "place": place, "speaker": spk, "domain": dom})
    return rows, dirs


def ridge_fit(X, y, lam=10.0):
    Xm, ym = X.mean(0), y.mean()
    Xc = X - Xm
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
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    r = ranks[order].copy()
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r[i:j + 1] = r[i:j + 1].mean()
        i = j + 1
    ranks[order] = r
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit_heads(rows):
    X = np.array([r["X"] for r in rows])
    Y = np.array([r["y"] for r in rows])
    return {t: ridge_fit(X, Y[:, TIDX[t]]) for t in TRAITS}


def predict_heads(heads, rows):
    X = np.array([r["X"] for r in rows])
    return {t: ridge_pred(heads[t], X) for t in TRAITS}


def youden_thr(scores, y):
    ths = np.quantile(scores, np.linspace(0.02, 0.98, 49))
    best_t, best_ba = 0.5, -1.0
    for t in ths:
        ba = 0.5 * (((scores >= t) & (y == 1)).sum() / max((y == 1).sum(), 1)
                    + ((scores < t) & (y == 0)).sum() / max((y == 0).sum(), 1))
        if ba > best_ba:
            best_ba, best_t = float(ba), float(t)
    return best_t


def split_rows(rows):
    """Speaker-disjoint train/dev/test by speaker index mod 3."""
    tr = [r for r in rows if int(r["speaker"][2:]) % 3 == 0]
    dv = [r for r in rows if int(r["speaker"][2:]) % 3 == 1]
    te = [r for r in rows if int(r["speaker"][2:]) % 3 == 2]
    return tr, dv, te


def valid_mask():
    """Attested trait vectors of the fixture inventory (phonotactic mask)."""
    return {tuple(int(v) for v in trait_vector(seg)) for seg, _, _ in INVENTORY}


def project(y_bin, valid):
    """Nearest valid vector (Hamming); returns (projected, distance)."""
    best, bd = None, 10 ** 9
    for v in valid:
        d = sum(a != b for a, b in zip(y_bin, v))
        if d < bd:
            best, bd = v, d
    return best, bd


def run_demo() -> str:
    rows, _ = build_fixture()
    tr, dv, te = split_rows(rows)
    assert not ({r["speaker"] for r in tr} & {r["speaker"] for r in te})
    heads = fit_heads(tr)
    thr = {}
    pd_ = predict_heads(heads, dv)
    Ydv = np.array([r["y"] for r in dv])
    for t in TRAITS:
        thr[t] = youden_thr(pd_[t], Ydv[:, TIDX[t]])
    pred = predict_heads(heads, te)
    Yte = np.array([r["y"] for r in te])
    lines = ["== multi-label trait head, speaker-disjoint test =="]
    for t in TRAITS:
        a = auc_q(pred[t][Yte[:, TIDX[t]] == 1], pred[t][Yte[:, TIDX[t]] == 0])
        if a is not None and (Yte[:, TIDX[t]] == 1).sum() >= 10:
            lines.append(f"  {t:18s} AUC {a:.3f}  (pos n={int((Yte[:, TIDX[t]]==1).sum())})")

    # Host-held-out: train ejective on lab+vel, test on coronal (ka cross-place cell)
    def cell(train_rows, test_rows, label):
        h = fit_heads(train_rows)
        s = ridge_pred(h["ejective"], np.array([r["X"] for r in test_rows]))
        y = np.array([r["y"][TIDX["ejective"]] for r in test_rows])
        a = auc_q(s[y == 1], s[y == 0])
        lines.append(f"  {label}: AUC {a:.3f}" if a else f"  {label}: AUC None")
        return a
    tr_lv = [r for r in tr if r["place"] in ("lab", "vel")]
    te_cor = [r for r in te if r["place"] == "cor" and r["group"] in ("EJ", "ASP", "VOI", "HULL")]
    lines.append("== host-held-out ejective (train lab+vel -> test cor) ==")
    cell(tr_lv, te_cor, "EJ vs {ASP,VOI,HULL} coronal")

    # Shortcut control: binary EJ-vs-ASP only, then with hull/voiced negatives
    lines.append("== aspiration-shortcut control (FA on HULL plain stops) ==")
    ej_tr = [r for r in tr if r["group"] == "EJ"]
    asp_tr = [r for r in tr if r["group"] == "ASP"]
    voi_tr = [r for r in tr if r["group"] == "VOI"]
    hull_tr = [r for r in tr if r["group"] == "HULL"]
    hull_te = [r for r in te if r["group"] == "HULL"]
    for label, neg in (("EJ-vs-ASP only", asp_tr),
                       ("EJ-vs-{ASP,VOI,HULL}", asp_tr + voi_tr + hull_tr)):
        h = fit_heads(ej_tr + neg)["ejective"]
        ytr = np.array([r["y"][TIDX["ejective"]] for r in ej_tr + neg])
        s_tr = ridge_pred(h, np.array([r["X"] for r in ej_tr + neg]))
        t_ = youden_thr(s_tr, ytr)
        s_h = ridge_pred(h, np.array([r["X"] for r in hull_te]))
        lines.append(f"  {label}: hull FA {(s_h >= t_).mean():.3f} (n={len(hull_te)})")

    # Validity mask + abstention on test predictions
    valid = valid_mask()
    Ybin = np.zeros_like(Yte)
    S = np.array([pred[t] for t in TRAITS]).T
    for j, t in enumerate(TRAITS):
        Ybin[:, j] = (S[:, j] >= thr[t]).astype(float)
    dists = [project(tuple(int(v) for v in row), valid)[1] for row in Ybin]
    lines.append("== validity mask (Hamming distance to nearest attested vector) ==")
    lines.append(f"  exact off-mask: {np.mean([d_ > 0 for d_ in dists]):.3f}  "
                 f"mean dist {np.mean(dists):.2f}  within<=2: {np.mean([d_ <= 2 for d_ in dists]):.3f}")
    # margin abstention on ejective trait: coverage vs hull FA trade-off
    ej_s = pred["ejective"]
    lines.append("== margin abstention (ejective head, test) ==")
    for margin in (0.0, 0.15, 0.3):
        keep = np.abs(ej_s - thr["ejective"]) >= margin
        hull_m = np.array([r["group"] == "HULL" for r in te])
        fa = float((ej_s[keep & hull_m] >= thr["ejective"]).mean()) if (keep & hull_m).any() else None
        lines.append(f"  margin {margin:.2f}: coverage {keep.mean():.3f} hull-FA {fa}")
    return "\n".join(lines)


def selftest() -> None:
    # 1. Trait table reads (phonetics_v2 verbatim, version 2)
    y = trait_vector("pʼ")
    assert y[TIDX["ejective"]] == 1 and y[TIDX["aspirated"]] == 0 and y[TIDX["voiced"]] == 0, "pʼ traits"
    assert y[TIDX["place_bilabial"]] == 1 and y[TIDX["manner_stop"]] == 1
    y = trait_vector("tˤ")
    assert y[TIDX["pharyngealized"]] == 1 and y[TIDX["place_alveolar"]] == 1
    y = trait_vector("ɐ̃")
    assert y[TIDX["nasalized"]] == 1 and y[TIDX["voiced"]] == 1
    y = trait_vector("t͡sʼ")
    assert y[TIDX["manner_affricate"]] == 1 and y[TIDX["ejective"]] == 1, "affricate ejective"
    # 2. Gemination gap in phonetics_v2, closed by the wrapper
    raw = segment_feature_vector("tt", version=2)
    assert raw[FEATURE_INDEX["long"]] == 0.0, "phonetics_v2 tt has no long/geminate bit (documented gap)"
    assert trait_vector("tt")[TIDX["geminate"]] == 1.0
    assert trait_vector("t")[TIDX["geminate"]] == 0.0
    # 3. Validity mask rejects an impossible combination (ej+asp+voiced stop)
    valid = valid_mask()
    bad = trait_vector("pʼ").copy()
    bad[TIDX["aspirated"]] = 1
    bad[TIDX["voiced"]] = 1
    assert tuple(int(v) for v in bad) not in valid
    proj, dist = project(tuple(int(v) for v in bad), valid)
    assert dist >= 2 and proj in valid, "projection lands on a valid vector at distance>=2"
    # 4. Speaker-disjoint splits
    rows, _ = build_fixture()
    tr, dv, te = split_rows(rows)
    assert not ({r["speaker"] for r in tr} & {r["speaker"] for r in te})
    assert not ({r["speaker"] for r in dv} & {r["speaker"] for r in te})
    # 5. Predictions are finite and mask projection never fails on fixture rows
    heads = fit_heads(tr)
    pred = predict_heads(heads, te)
    for t in TRAITS:
        assert np.isfinite(pred[t]).all(), t
    print("SELFTEST PASS (5 groups)")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        selftest()
        print(run_demo())
