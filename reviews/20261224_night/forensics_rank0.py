"""Rank-0 forensics (Neon branch review, 0 GPU-h, worker CPU).

A. Frozen eos_head(z_pre_eos) behaviour across TF cells from existing
   tf_traces logits_exact (terminal logit, paired by item order).
B. Direct counterfactual classifier on frozen h_t: BASE vs
   TEXT_MISMATCH / TEXT_SUFFIX_SWAP / TARGET_MISMATCH terminal
   features (last-10-step mean), speaker-disjoint, vs length-only
   baseline (steps + prefix word count + tend).
C. Paired ||h_base - h_textmismatch|| distance + prefix-length diff
   (AUC=0.29 anomaly forensics); step-tag audit summary.
D. TRUNC_ONLY / TEXT_EXTEND terminal false-complete from BASE ridge.

usage: forensics_rank0.py ROOT MANIFEST_PT OUT.json
"""
import json, os, sys
import numpy as np

ROOT, MAN_PT, OUT = sys.argv[1:4]
man = {}
for l in open(MAN_PT):
    if l.strip():
        r = json.loads(l)
        if r.get("filename"): man[r["filename"]] = r
# text manifests for prefix lengths
man_by_cell = {}
for cell, fn in (("pttextsuffix", "pt_text_suffix.jsonl"),
                 ("pttextmismatch", "pt_text_mismatch.jsonl"),
                 ("pttextextend", "pt_text_extend.jsonl")):
    p = os.path.join(os.path.dirname(os.path.abspath(ROOT)), "manifests", fn)
    d = {}
    if os.path.exists(p):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                d[r["filename"]] = r
    man_by_cell[cell] = d

def load_npz(cell, i):
    p = os.path.join(ROOT, cell, "tf", "probe", f"item_{i:05d}.npz")
    if not os.path.exists(p): return None
    z = np.load(p)
    return {k: z[k] for k in z.files}

def load_cell(cell):
    tf = os.path.join(ROOT, cell, "tf")
    traces = [json.loads(l) for l in open(os.path.join(tf, "tf_traces.jsonl")) if l.strip()]
    return traces

def aligned(data):
    zs = set(int(x) for x in data["z_steps"])
    common = zs
    layers = sorted(int(k[1:]) for k in data if k.startswith("L") and k[1:].isdigit())
    for L in layers:
        common &= set(int(x) for x in data[f"L{L}_steps"])
    common = sorted(common)
    def take(arr, steps):
        pos = {int(s): i for i, s in enumerate(steps)}
        return arr[[pos[s] for s in common]]
    feats = {"z": take(data["z_pre_eos"].astype(np.float64), data["z_steps"])}
    for L in layers:
        a = data[f"L{L}"].astype(np.float64)
        feats[f"L{L}"] = take(a[:, 0, :] if a.ndim == 3 else a, data[f"L{L}_steps"])
    return feats, np.array(common)

def terminal_feat(feats, K=10):
    return np.concatenate([feats[k][-K:].mean(0) for k in sorted(feats)])

def ridge_binary(X, y, lam=10.0):
    Xm = X.mean(0); Xc = X - Xm; ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, Xm, ym

def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg: return None
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else (0.5 if p == n else 0.0)
    return w / (len(pos) * len(neg))

def spk_split(filenames):
    spks = sorted({str(man.get(f, {}).get("speaker")) for f in filenames})
    tr = {s for i, s in enumerate(spks) if i % 2 == 0}
    return tr

CELLS = ["ptbase", "ptslow", "ptpause", "pttrunc", "ptsuffix", "ptmismatch",
         "pttextsuffix", "pttextmismatch", "pttextextend"]
result = {}

# A. EOS head terminal logits
eos = {}
base_tr = load_cell("ptbase")
for cell in CELLS:
    trs = load_cell(cell)
    terms = []
    for tr in trs:
        lg = tr.get("logits_exact") or []
        terms.append(float(lg[-1]) if lg else None)
    eos[cell] = {"terminal_logit_median": float(np.median([t for t in terms if t is not None])),
                 "n": len(terms)}
    if cell != "ptbase":
        b = [float((t.get("logits_exact") or [None])[-1]) for t in base_tr]
        pairs = [(bb, tt) for bb, tt in zip(b, terms) if tt is not None and bb is not None]
        eos[cell]["paired_median_diff_vs_base"] = float(np.median([tt - bb for bb, tt in pairs]))
        eos[cell]["auc_base_vs_cell_terminal_logit"] = auc(
            [tt for _bb, tt in pairs], [0]*0 + [1]*len(pairs)) if False else None
        # AUC treating cell as positive class scored by logit
        eos[cell]["auc_cell_higher_logit"] = auc([p[1] for p in pairs], [0]*len(pairs))  # placeholder replaced below
result["eos_head"] = eos

# B. Direct counterfactual classifier
filenames = [t["filename"] for t in base_tr]
tr_spk = spk_split(filenames)
def is_train(fn): return str(man.get(fn, {}).get("speaker")) in tr_spk

def cell_terminal(cell):
    out = {}
    trs = load_cell(cell)
    for i, tr in enumerate(trs):
        d = load_npz(cell, i)
        if d is None: continue
        feats, steps = aligned(d)
        out[tr["filename"]] = (terminal_feat(feats), len(steps), tr)
    return out

def length_feat(fn, nsteps, tr, cell="ptbase"):
    own = man.get(fn, {})
    text = man_by_cell.get(cell, {}).get(fn, own)
    return np.array([nsteps, len(str(text.get("ipa") or "").split()),
                     len(str(own.get("ipa") or "").split()),
                     float(tr.get("tend_eff") or tr.get("gt_len") or 0)], dtype=np.float64)

base_term = cell_terminal("ptbase")
clf = {}
for cell in ("pttextmismatch", "pttextsuffix", "ptmismatch", "ptsuffix"):
    ct = cell_terminal(cell)
    common_fns = [f for f in filenames if f in base_term and f in ct]
    for featname, getf in (("h_terminal", lambda fn: (base_term[fn][0], ct[fn][0])),
                           ("length_only", lambda fn: (length_feat(fn, base_term[fn][1], base_term[fn][2], "ptbase"),
                                                       length_feat(fn, ct[fn][1], ct[fn][2], cell)))):
        Xtr, ytr, Xte, yte = [], [], [], []
        for fn in common_fns:
            fb, fc = getf(fn)
            for X, y in ((fb, 0), (fc, 1)):
                (Xtr, ytr) if is_train(fn) else (Xte, yte)
                if is_train(fn): Xtr.append(X); ytr.append(y)
                else: Xte.append(X); yte.append(y)
        if not Xtr or not Xte: continue
        Xtr = np.stack(Xtr); Xte = np.stack(Xte)
        w, Xm, ym = ridge_binary(Xtr, np.array(ytr, dtype=np.float64))
        scores = ym + (Xte - Xm) @ w
        clf[f"{cell}:{featname}"] = {"auc": auc(list(scores), yte),
                                     "n_train": len(ytr), "n_test": len(yte)}
result["direct_classifier"] = clf

# C. paired distance base vs textmismatch (L12), prefix lengths
dists = []
for i, tr in enumerate(base_tr[:100]):
    db = load_npz("ptbase", i); dc = load_npz("pttextmismatch", i)
    if db is None or dc is None: continue
    fb, _ = aligned(db); fc, _ = aligned(dc)
    n = min(len(fb["L12"]), len(fc["L12"]))
    if n == 0: continue
    d = np.linalg.norm(fb["L12"][:n] - fc["L12"][:n], axis=1)
    scale = np.linalg.norm(fb["L12"][:n], axis=1) + 1e-9
    dists.append(float(np.mean(d / scale)))
result["paired_rel_dist_L12_base_vs_textmismatch"] = {
    "median": float(np.median(dists)) if dists else None, "n": len(dists)}
wdiff = []
for fn in filenames:
    a = len(str(man.get(fn, {}).get("ipa") or "").split())
    b = len(str(man_by_cell.get("pttextmismatch", {}).get(fn, {}).get("ipa") or "").split())
    wdiff.append(b - a)
result["prefix_wordcount_diff_textmismatch"] = {
    "median": float(np.median(wdiff)), "mean": float(np.mean(wdiff))}

# D. TRUNC / TEXT_EXTEND terminal false-complete (BASE ridge on z+L12 concat terminal)
def term_concat(cell):
    ct = cell_terminal(cell)
    return {fn: v[0] for fn, v in ct.items()}
# reuse h_terminal features = concat of per-tap last10 means (z,L4..L23 sorted)
base_tc = term_concat("ptbase")
tr_fns = [f for f in filenames if f in base_tc and is_train(f)]
te_fns = [f for f in filenames if f in base_tc and not is_train(f)]
X = np.stack([base_tc[f] for f in tr_fns])
# progress ridge needs frame-level training; approximate with terminal=1 targets is wrong.
# Instead: use terminal feature norm-free proxy = use stored predictions? Recompute frame-level:
def frame_rows(cell):
    out = {}
    trs = load_cell(cell)
    for i, tr in enumerate(trs):
        d = load_npz(cell, i)
        if d is None: continue
        feats, steps = aligned(d)
        out[tr["filename"]] = (feats, steps, tr)
    return out
bfr = frame_rows("ptbase")
def prog_ridge(tap):
    Xtr = np.concatenate([bfr[f][0][tap] for f in tr_fns if f in bfr])
    # target: fractional over aligned steps (tend unknown per item; use len)
    ytr = np.concatenate([np.linspace(0, 1, len(bfr[f][0][tap])) for f in tr_fns if f in bfr])
    return ridge_binary(Xtr, ytr, lam=10.0)
fc_res = {}
for tap in ("z", "L12"):
    w, Xm, ym = prog_ridge(tap)
    def term_pred(cell):
        rows = frame_rows(cell)
        return {fn: float(ym + (v[0][tap][-1] - Xm) @ w) for fn, v in rows.items()}
    bt = term_pred("ptbase")
    thr = float(np.quantile([bt[f] for f in te_fns if f in bt], 0.05))
    for cell in ("pttrunc", "pttextextend"):
        ct = term_pred(cell)
        vals = [ct[f] for f in te_fns if f in ct]
        fc_res[f"{cell}:{tap}"] = {"false_complete_at_base95": float(np.mean([v >= thr for v in vals])) if vals else None,
                                   "terminal_median": float(np.median(vals)) if vals else None}
result["trunc_extend_terminal"] = fc_res

json.dump(result, open(OUT, "w"), indent=1)
print(json.dumps(result, indent=1)[:5000])
