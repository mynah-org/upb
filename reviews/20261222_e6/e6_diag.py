#!/usr/bin/env python3
"""E6 CPU diagnostic per Neon EOS review (2026-12-22).

On frozen free-running z-state dumps (PAR-era arms R1, D3A3000, E4C3000):
  H4: ridge probes of remaining/elapsed content from z[t], partial R^2
      beyond covariates (t, Tend, Lsym); head-direction alignment.
  H2: Mahalanobis drift in PCA space, pre-cutoff elevation for early items.
  H5: stop-error regression on Lsym/Tend (prompt length is constant 5s
      in eval voice_sec, so that arm is untestable here).
Frames restricted to t < Tend (pre-end). Grouped CV by item.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, 'experiments/r9/next')
import eos_replay as er  # noqa: E402

FPS = er.FPS
RNG = np.random.default_rng(20261222)
ROOT = os.path.dirname(os.path.abspath(__file__))
REP = os.path.dirname(os.path.dirname(ROOT))


def p(*a):
    return os.path.join(REP, *a)


ARMS = {
    'R1': dict(
        items=p('reviews/20261221_eosmech/R1/items.jsonl'),
        traces={'pt': p('reviews/20261221_eosmech/R1/EOSDUMP-S60-R1B/pt11/eos_traces.jsonl'),
                'pv': p('reviews/20261222_e6/raw/R1/pv11/eos_traces.jsonl')},
        dumps={'pt': (p('reviews/20261221_eosmech/dump_R1/dump_index.jsonl'),
                      p('reviews/20261221_eosmech/dump_R1')),
               'pv': (p('reviews/20261222_e6/raw/R1/pv11/dump_index.jsonl'),
                      p('reviews/20261222_e6/raw/R1/pv11'))},
        head=p('reviews/20261221_eosmech/r1s11.npz')),
    'D3A3000': dict(
        items=p('reviews/20261221_eosmech/D3A3000/items.jsonl'),
        traces={'pt': p('reviews/20261221_eosmech/D3A3000/EOSDUMP-S61-D3AR1-C3000/pt11/eos_traces.jsonl'),
                'pv': p('reviews/20261222_e6/raw/D3A3000/pv11/eos_traces.jsonl')},
        dumps={'pt': (p('reviews/20261221_eosmech/dump_D3A3000/dump_index.jsonl'),
                      p('reviews/20261221_eosmech/dump_D3A3000')),
               'pv': (p('reviews/20261222_e6/raw/D3A3000/pv11/dump_index.jsonl'),
                      p('reviews/20261222_e6/raw/D3A3000/pv11'))},
        head=p('reviews/20261221_eosmech/d3a3000.npz')),
    'E4C3000': dict(
        items=p('reviews/20261221_e4harvest/e4_eos_items.jsonl'),
        traces={'pt': p('reviews/20261222_e6/raw/E4C3000/pt11/eos_traces.jsonl'),
                'pv': p('reviews/20261222_e6/raw/E4C3000/pv11/eos_traces.jsonl')},
        dumps={'pt': (p('reviews/20261222_e6/raw/E4C3000/pt11/dump_index.jsonl'),
                      p('reviews/20261222_e6/raw/E4C3000/pt11')),
               'pv': (p('reviews/20261222_e6/raw/E4C3000/pv11/dump_index.jsonl'),
                      p('reviews/20261222_e6/raw/E4C3000/pv11'))},
        head=None),  # E4 head not relayed; PAR head used, flagged
}
PAR_HEAD = p('reviews/20261221_eosmech/parent23.npz')


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def fire_frame(logits, thr=-1.0):
    frames, fired, _ = er.stop_frame(list(logits), thr, countdown=1)
    return (int(frames) if fired else None)


def classify_item(it, stop):
    if stop is None:
        return 'never'
    return er.classify(stop, True, it['end_min'], it['end_max'])


def ridge_fit(X, y, lam):
    Xa = np.hstack([X, np.ones((len(X), 1))])
    A = Xa.T @ Xa + lam * np.eye(Xa.shape[1])
    A[-1, -1] -= lam
    w = np.linalg.solve(A, Xa.T @ y)
    return w


def ridge_pred(X, w):
    return np.hstack([X, np.ones((len(X), 1))]) @ w


def r2_of(y, pred):
    ss = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - pred) ** 2) / ss) if ss > 0 else float('nan')


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def panel_data(arm, panel):
    cfg = ARMS[arm]
    items = {r['id']: r for r in load_jsonl(cfg['items'])}
    traces = {(r['filename'], r.get('seed', 11)): r['eos']
              for r in load_jsonl(cfg['traces'][panel])}
    idx_path, base = cfg['dumps'][panel]
    didx = {r['filename']: r for r in load_jsonl(idx_path)}
    rows = []
    for iid, it in items.items():
        if it.get('end_min') is None or it.get('end_max') is None:
            continue
        parts = iid.split('|')
        if len(parts) != 3:
            continue
        fname, seed = parts[1], int(parts[2])
        lang_p = 'pt' if fname.startswith('pt__') else 'pv'
        if lang_p != panel or fname not in didx:
            continue
        logits = traces.get((fname, seed))
        if logits is None:
            continue
        stop = fire_frame(logits)
        cls = classify_item(it, stop)
        tend = 0.5 * (it['end_min'] + it['end_max']) * FPS
        ipa = didx[fname].get('ipa', '')
        rows.append(dict(id=iid, fname=fname, cls=cls, stop=stop,
                         tend=tend, lsym=len(ipa.replace(' ', '')),
                         file=os.path.join(base, didx[fname]['file'])))
    return rows


def build_frames(rows):
    """Pre-end frames from good/early items."""
    X, rem, ela, cov, grp, cls_arr, tarr = [], [], [], [], [], [], []
    for r_i, r in enumerate(rows):
        if r['cls'] not in ('good', 'early'):
            continue
        z = np.load(r['file'])['z'].astype(np.float32)
        n = min(int(r['tend']), len(z))
        if n < 5:
            continue
        X.append(z[:n]); rem.append(r['tend'] - np.arange(n))
        ela.append(np.arange(n, dtype=float))
        tt = np.arange(n, dtype=float)
        cov.append(np.column_stack([tt, np.full(n, r['tend']),
                                    np.full(n, r['lsym'])]))
        grp.append(np.full(n, r_i)); cls_arr += [r['cls']] * n
        tarr.append(np.arange(n, dtype=float))
    if not X:
        return None
    return (np.vstack(X), np.concatenate(rem), np.concatenate(ela),
            np.vstack(cov), np.concatenate(grp), np.array(cls_arr),
            np.concatenate(tarr))


def grouped_oof(X, y, cov, grp, lam_frac=0.01, k=5):
    items = np.unique(grp)
    perm = RNG.permutation(items)
    fold_of = {it: i % k for i, it in enumerate(perm)}
    folds = np.array([fold_of[g] for g in grp])
    pred_z = np.full(len(y), np.nan); pred_c = np.full(len(y), np.nan)
    pred_b = np.full(len(y), np.nan)
    for f in range(k):
        tr, te = folds != f, folds == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr = (X[tr] - mu) / sd; Xte = (X[te] - mu) / sd
        cmu, csd = cov[tr].mean(0), cov[tr].std(0) + 1e-9
        Ctr = (cov[tr] - cmu) / csd; Cte = (cov[te] - cmu) / csd
        lam = lam_frac * tr.sum()
        wz = ridge_fit(Xtr, y[tr], lam)
        wc = ridge_fit(Ctr, y[tr], 1.0)
        wb = ridge_fit(np.hstack([Xtr, Ctr]), y[tr], lam)
        pred_z[te] = ridge_pred(Xte, wz)
        pred_c[te] = ridge_pred(Cte, wc)
        pred_b[te] = ridge_pred(np.hstack([Xte, Cte]), wb)
    return pred_z, pred_c, pred_b


def boot_dr2(y, p_both, p_cov, grp, n_boot=400):
    """Item-bootstrap CI for incremental R^2 (both - cov-only)."""
    items = np.unique(grp)
    by = {it: np.nonzero(grp == it)[0] for it in items}
    ss_tot = np.sum((y - y.mean()) ** 2)
    out = []
    for _ in range(n_boot):
        pick = RNG.choice(items, size=len(items), replace=True)
        idx = np.concatenate([by[i] for i in pick])
        sse_b = np.sum((y[idx] - p_both[idx]) ** 2)
        sse_c = np.sum((y[idx] - p_cov[idx]) ** 2)
        sst = np.sum((y[idx] - y[idx].mean()) ** 2)
        out.append((sse_c - sse_b) / sst if sst > 0 else np.nan)
    out = np.array(out)
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def analyze_panel(arm, panel, head_W):
    rows = panel_data(arm, panel)
    from collections import Counter
    cls_counts = dict(Counter(r['cls'] for r in rows))
    fr = build_frames(rows)
    res = dict(arm=arm, panel=panel, n_items=len(rows), cls=cls_counts)
    if fr is None:
        res['error'] = 'no frames'
        return res
    X, rem, ela, cov, grp, cls_arr, tarr = fr
    res['n_frames'] = int(len(X))
    res['n_probe_items'] = int(len(np.unique(grp)))
    cov_tl = cov[:, [0, 2]]  # [t, Lsym] only: Tend would leak the target
    pz, pc, pb = grouped_oof(X, rem.astype(float), cov_tl, grp)
    res['rem_R2_z'] = r2_of(rem, pz)
    res['rem_R2_cov'] = r2_of(rem, pc)
    res['rem_R2_both'] = r2_of(rem, pb)
    lo, hi = boot_dr2(rem.astype(float), pb, pc, grp)
    res['rem_dR2_partial'] = res['rem_R2_both'] - res['rem_R2_cov']
    res['rem_dR2_CI95'] = [lo, hi]
    pz_e, _, _ = grouped_oof(X, ela, cov, grp)
    res['ela_R2_z'] = r2_of(ela, pz_e)
    # full-data probe weights (standardized space) for head alignment
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    lam = 0.01 * len(X)
    w_rem = ridge_fit(Xs, rem.astype(float), lam)[:-1]
    w_ela = ridge_fit(Xs, ela, lam)[:-1]
    w_rem_perp = w_rem - (w_rem @ w_ela) / (w_ela @ w_ela + 1e-300) * w_ela
    W = head_W / sd  # head acts on raw z; map probe to raw space comparably
    res['cos_head_elapsed'] = cos(W, w_ela)
    res['cos_head_remaining'] = cos(W, w_rem)
    res['cos_head_rem_perp'] = cos(W, w_rem_perp)
    # drift: PCA on good items pre-end frames
    good_mask = cls_arr == 'good'
    if good_mask.sum() < 200:
        res['drift_bins_u'] = {'skipped': 'fewer than 200 good frames'}
        res['h5'] = _h5(rows)
        return res
    G = X[good_mask].astype(np.float64)
    if len(G) > 20000:
        G = G[RNG.choice(len(G), 20000, replace=False)]
    mu_g = G.mean(0)
    _, _, Vt = np.linalg.svd(G - mu_g, full_matrices=False)
    V = Vt[:64].T
    PG = (G - mu_g) @ V
    var = PG.var(0) + 1e-9
    P = ((X.astype(np.float64) - mu_g) @ V)
    dm = np.sum(P ** 2 / var, axis=1)
    tend_fr = np.array([rows[g]['tend'] for g in grp])
    u = tarr - tend_fr
    bins = {}
    for lo_b in range(-125, 0, 25):
        m = (u >= lo_b) & (u < lo_b + 25)
        bins[f'[{lo_b},{lo_b+25})'] = {
            'good': float(dm[m & good_mask].mean()) if (m & good_mask).any() else None,
            'early': float(dm[m & (cls_arr == 'early')].mean())
                     if (m & (cls_arr == 'early')).any() else None}
    res['drift_bins_u'] = bins
    res['h5'] = _h5(rows)
    return res


def _h5(rows):
    fired = [r for r in rows if r['stop'] is not None]
    if len(fired) >= 10:
        e = np.array([r['stop'] - r['tend'] for r in fired])
        D = np.column_stack([np.ones(len(fired)),
                             [r['lsym'] for r in fired],
                             [r['tend'] for r in fired]])
        beta, *_ = np.linalg.lstsq(D, e, rcond=None)
        boots = []
        for _ in range(1000):
            ii = RNG.integers(0, len(e), len(e))
            try:
                b, *_ = np.linalg.lstsq(D[ii], e[ii], rcond=None)
                boots.append(b)
            except np.linalg.LinAlgError:
                pass
        boots = np.array(boots)
        return dict(n=len(fired),
                         beta_lsym=float(beta[1]), beta_lsym_CI95=[
                             float(np.percentile(boots[:, 1], 2.5)),
                             float(np.percentile(boots[:, 1], 97.5))],
                         beta_tend=float(beta[2]), beta_tend_CI95=[
                             float(np.percentile(boots[:, 2], 2.5)),
                             float(np.percentile(boots[:, 2], 97.5))],
                         resid_sd=float(np.std(e - D @ beta)))
    return None


def main():
    out = {}
    heads = {}
    for arm in ARMS:
        hp = ARMS[arm]['head'] or PAR_HEAD
        heads[arm] = np.load(hp)['W'].ravel().astype(np.float64)
        heads[arm + '_src'] = hp
    for arm in ARMS:
        for panel in ('pt', 'pv'):
            print(f'== {arm} {panel} ==', flush=True)
            r = analyze_panel(arm, panel, heads[arm])
            out[f'{arm}:{panel}'] = r
            print(json.dumps({k: r[k] for k in r if k != 'drift_bins_u'},
                             indent=1)[:1500], flush=True)
    meta = {a + '_head_src': heads[a + '_src'] for a in ARMS}
    res = dict(meta=meta, panels=out,
               note='E4 head: PAR head used (E4 head npz not relayed). '
                    'Lsym = IPA chars ex-spaces (proxy). Prompt length '
                    'constant (voice_sec=5) in eval.')
    with open(os.path.join(ROOT, 'e6_results.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print('WROTE e6_results.json')


if __name__ == '__main__':
    main()
