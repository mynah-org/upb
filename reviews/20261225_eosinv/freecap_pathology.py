"""Natural free-running divergence test for TF-trained (a) heads.

The deranged-prefix mismatch capture (FREECAP/pt_mismatch) is a faithful
generation of a wrong plan: plan and realization agree, so plan-consistency
heads correctly see nothing (measured AUC ~0.50). The variant-(a)
free-running question is instead whether TF-trained p_hat/m_hat track the
model's OWN plan on natural defects: premature-proxy generations
(duration_ratio < 0.8 vs reference, from FREECAP/pt evaluator results) should
show terminal p_hat < 1 if the cursor is decoupled from EOS emission, or
p_hat ~ 1 if the cursor jumps with EOS (H-PARALLEL discriminator).

Design: retrain z and zL12L20 heads exactly as freecap_eval (same TF cells,
same speaker split, closed-form ridge -> identical heads), apply to
FREECAP/pt items grouped by ratio band (premature / in-band / late).
Report per-item terminal p_hat, terminal m_hat, frame-max m_hat, last-10%
mean p_hat; group medians + AUC premature-vs-inband for terminal p_hat
(expected direction: premature LOWER) and frame-max m_hat (higher).
Clock baseline: terminal clock = 1.0 always (trivially), ratio itself is the
proxy label so no clock comparison is claimed beyond that tautology.
Labels are duration-ratio proxies, not content verdicts.

usage: freecap_pathology.py TF_ROOT MAN_PT FREECAP_PT_DIR EV_RESULTS OUT.json
"""
import glob
import importlib.util
import json
import os
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("m1a", "/tmp/m1_analysis.py")
m1a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m1a)

TF_ROOT, MAN_PT, FREE_DIR, EV_RESULTS, OUT = sys.argv[1:6]
man = {}
for l in open(MAN_PT):
    if l.strip():
        r = json.loads(l)
        if r.get("filename"):
            man[r["filename"]] = r
CELLS_ON = ["ptbase", "ptslow", "ptfast", "ptpause", "pttrunc"]
CELLS_DIV = ["pttextmismatch", "ptmismatch", "pttextsuffix", "ptsuffix"]
data = {}
for c in CELLS_ON + CELLS_DIV:
    data[c] = m1a.cell_arrays(TF_ROOT, c, man)
tr_spk = m1a.speaker_split(data["ptbase"])


def split(rows):
    return ([r for r in rows if str(r["speaker"]) in tr_spk],
            [r for r in rows if str(r["speaker"]) not in tr_spk])


def diverged_mask(r):
    if r["kind"] == "mismatch":
        return np.ones(len(r["p"]), dtype=bool)
    if r["kind"] == "suffix":
        return (r["p"] >= 0.7 - 1e-9) & (np.arange(len(r["p"])) >= int(0.7 * r["T"]))
    return np.zeros(len(r["p"]), dtype=bool)


def ridge_fit(X, y, lam=10.0):
    Xm = X.mean(0); Xc = X - Xm; ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, Xm, ym


def ridge_pred(m, X):
    w, Xm, ym = m
    return ym + (X - Xm) @ w


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else (0.5 if p == n else 0.0)
    return w / (len(pos) * len(neg))


# free-running rows (same loader logic as freecap_eval.load_free)
def load_free(cell_dir):
    traces = [json.loads(l) for l in open(os.path.join(cell_dir, "ev", "eos_traces.jsonl")) if l.strip()]
    npzs = sorted(glob.glob(os.path.join(cell_dir, "tf", "probe", "item_*.npz")))
    rows = []
    for i, p in enumerate(npzs):
        if i >= len(traces):
            break
        d = np.load(p)
        layers = sorted(int(k[1:]) for k in d.files
                        if k.startswith("L") and k[1:].isdigit()
                        and f"L{k[1:]}_steps" in d.files)
        z = d["z_pre_eos"].astype(np.float64)
        zsteps = [int(x) for x in d["z_steps"]]
        common = set(zsteps)
        for L in layers:
            common &= {int(x) for x in d[f"L{L}_steps"]}
        if "Z_steps" in d.files:
            common &= {int(x) for x in d["Z_steps"]}
        common = sorted(common)
        if not common:
            continue

        def take(arr, steps):
            pos = {int(s): j for j, s in enumerate(steps)}
            a = arr[[pos[s] for s in common]].astype(np.float64)
            return a[:, 0, :] if a.ndim == 3 else a

        feats = {"z": take(z, zsteps)}
        for L in layers:
            feats[f"L{L}"] = take(d[f"L{L}"], d[f"L{L}_steps"])
        if "Z" in d.files:
            feats["Z"] = take(d["Z"], d["Z_steps"]).reshape(len(common), -1)
        rows.append({"feats": feats, "filename": traces[i].get("filename")})
    return rows


free_rows = load_free(FREE_DIR)
ev = json.load(open(EV_RESULTS))
ratio_by_fn = {r["filename"]: r.get("duration_ratio") for r in ev.get("records", [])}


def band(ratio):
    if ratio is None:
        return "unknown"
    if ratio < 0.8:
        return "premature"
    if ratio > 1.25:
        return "late"
    return "inband"


ARMS = {"z": ["z"], "zL12L20": ["z", "L12", "L20"]}
out = {"arms": {}, "n_free": len(free_rows)}
for arm, taps in ARMS.items():
    def feats_of(r):
        return np.concatenate([r["feats"][t] for t in taps], axis=1)
    Xtr = np.concatenate([feats_of(r) for c in CELLS_ON for r in split(data[c])[0]])
    ytr = np.concatenate([r["p"] for c in CELLS_ON for r in split(data[c])[0]])
    p_model = ridge_fit(Xtr, ytr)
    Xm_, ym_ = [], []
    for c in CELLS_ON:
        for r in split(data[c])[0]:
            Xm_.append(feats_of(r)); ym_.append(np.zeros(len(r["p"])))
    for c in CELLS_DIV:
        for r in split(data[c])[0]:
            Xm_.append(feats_of(r)); ym_.append(diverged_mask(r).astype(np.float64))
    m_model = ridge_fit(np.concatenate(Xm_), np.concatenate(ym_))
    groups = {"premature": [], "inband": [], "late": [], "unknown": []}
    items = []
    for r in free_rows:
        X = feats_of(r)
        ph = ridge_pred(p_model, X)
        mh = ridge_pred(m_model, X)
        b = band(ratio_by_fn.get(r["filename"]))
        rec = {"filename": r["filename"], "band": b,
               "ratio": ratio_by_fn.get(r["filename"]),
               "p_terminal": float(ph[-1]),
               "p_last10_mean": float(ph[max(0, int(0.9 * len(ph))):].mean()),
               "m_terminal": float(mh[-1]),
               "m_framemax": float(mh.max())}
        items.append(rec)
        groups[b].append(rec)
    def med(g, k):
        return float(np.median([r[k] for r in g])) if g else None
    prem_p = [r["p_terminal"] for r in groups["premature"]]
    inb_p = [r["p_terminal"] for r in groups["inband"]]
    prem_m = [r["m_framemax"] for r in groups["premature"]]
    inb_m = [r["m_framemax"] for r in groups["inband"]]
    out["arms"][arm] = {
        "taps": taps,
        "groups": {g: {"n": len(v), "p_terminal_median": med(v, "p_terminal"),
                       "p_last10_median": med(v, "p_last10_mean"),
                       "m_terminal_median": med(v, "m_terminal"),
                       "m_framemax_median": med(v, "m_framemax")}
                   for g, v in groups.items()},
        "auc_p_terminal_premature_lower": auc([-x for x in prem_p], [-x for x in inb_p]),
        "auc_m_framemax_premature_higher": auc(prem_m, inb_m),
        "items": items,
    }
    print(arm, json.dumps(out["arms"][arm]["groups"]), flush=True)
    print(arm, "AUC p_term(low=prem)", out["arms"][arm]["auc_p_terminal_premature_lower"],
          "AUC m_max", out["arms"][arm]["auc_m_framemax_premature_higher"], flush=True)

with open(OUT, "w") as fh:
    json.dump(out, fh, indent=1)
print("WROTE", OUT)
