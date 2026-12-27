#!/usr/bin/env python3
"""GENmimi frame-lag sweep: E2 Stage-0 paradox audit (EOS_DOMAINSHIFT_NOTES E2).

Question (notes section E2 Stage-0, conditional on Neon Q4): the GENmimi
cell scored GENmimi->GENmimi broad-class AUC 0.527, BELOW GENmimi->
GENflow 0.618 -- anomalous for a pure representation reading and the
signature of a frame-lag/alignment defect in the GENmimi capture path
(Mimi encode latency, +/-1-frame window shift). This tool sweeps probe
lag and reports broad-class AUC per lag, so the H1 domain-shift reading
can be conditioned on the lag result BEFORE any space claim. It
measures alignment only: a lag peak is not phonetic evidence, and no
threshold is proposed here (decision rule lives in the notes).

LAG CONVENTION (binding for every output of this tool):
  lag L pairs feature frame X[t+L] with label y[t], t and t+L in the
  SAME sequence (never across a sequence/speaker boundary, never
  wrapped). A peak at L=+2 means the features are DELAYED by 2 frames
  w.r.t. the labels (X at t+2 carries the content labelled at t).
  Edge frames with no partner are dropped, not padded.

PROBE: one standardized ridge per broad class, one-vs-rest, exactly
the repo sibling form (experiments/r9/next/residual_head_screen.py
class Ridge, lam=10.0 default): standardize by train mean/std (sd
floor 1e-12 -> 1.0), solve (Xn^T Xn + lam I) w = Xn^T (y - mean_y) via
np.linalg.solve with lstsq fallback. AUC is the tie-averaged rank AUC
(sibling auc_q form). Macro AUC = unweighted mean of eligible
per-class AUCs. For exactly two classes only the positive (largest,
sorted-last) class is scored -- the other is its mirror. A class is
eligible at a lag iff train/test positives AND train/test negatives
each reach --min-support (default 5); ineligible classes are listed
in the output, never silently dropped. Pure numpy; no sklearn.

INPUT NPZ SCHEMA (one or more files, loaded ONE AT A TIME, in order):
  X        [frames, d] float        REQUIRED. Per-frame activations.
  y        [frames] labels          EITHER frame labels: int class ids
                                    (broad classes; <0 = unlabelled,
                                    excluded as targets but the frame
                                    still occupies a lag position) or
                                    strings ("" = unlabelled).
  spans    [n_spans, 3] ints        OR span labels instead of y:
                                    columns (start, end_exclusive,
                                    class_id) in this file's frame
                                    coordinates. Overlapping, empty or
                                    out-of-bounds spans refuse.
  span_start / span_end / span_y    OR the same spans as three arrays
                                    (span_y may be strings).
  spk (alias speaker/speakers)      [frames] speaker id per frame.
  seq (alias seq_id/item_id)        [frames] sequence id per frame;
                                    lag never crosses seq OR speaker
                                    changes. Absent = one sequence per
                                    file. Multiple files: seq ids are
                                    offset so sequences never merge.
  item_meta                         ignored (present in the domshift RT
                                    sidecar; keys X/y/spk/item_meta).
  Mixing y and spans in one file, or spk present in some files only,
  refuses (ambiguous/mixed schema). allow_pickle=False: object arrays
  refuse rather than unpickle.

SPLIT (before lagging; a lagged pair takes the side of its label
frame t, and group construction guarantees t+L shares its speaker):
  auto (default): speaker-disjoint if spk given (sorted speakers,
  test = odd indices -- the domshift m3 even/odd form); else
  seq-disjoint (odd seqs to test); else seeded frame shuffle
  (WEAK, recorded as such). One speaker with --split-mode speaker
  (or auto) FAILS CLOSED instead of silently falling back.
  --split-mode forces speaker|seq|frame.

FAIL-CLOSED (SystemExit with cause, sibling `fail` form): missing
file/key, X not 2-D / empty / non-finite, length mismatches, <2
labelled classes, no eligible class at any lag, unverifiable split.

usage:
  genmimi_lag_sweep.py IN.npz [IN2.npz ...] --out OUT.json
      [--max-lag 5] [--ridge-lam 10] [--seed 0] [--min-support 5]
      [--split-mode auto|speaker|seq|frame] [--bootstrap N]
      [--null-shuffle]
  genmimi_lag_sweep.py --selftest

--bootstrap N: frame-level bootstrap CI per lag on the TEST pairs
(resample test pairs with replacement, seeded; eligibility fixed
from the full test pairs). Frame-level, not speaker-level: frames
are correlated, so these CIs are optimistic -- recorded as a limit.
--null-shuffle: additionally rerun the whole sweep with frame labels
permuted (seeded) and report it as the `null_shuffle` arm.

--selftest: synthetic planted lag +2 (features delayed 2 frames w.r.t.
block labels, speaker-disjoint split) must peak at lag +2, and a
within-sequence shuffled-labels null must stay at chance. Exit 0
only when every check passes; the summary JSON is printed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCHEMA = "upb-genmimi-lag-sweep/1"
DEFAULT_MAX_LAG = 5
DEFAULT_RIDGE_LAM = 10.0


def fail(msg):
    raise SystemExit(f"genmimi_lag_sweep: FAIL-CLOSED: {msg}")


# ------------------------------------------------------------------ AUC --
def auc_rank(pos, neg):
    """Tie-averaged rank AUC (sibling auc_q form). None if a side empty."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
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


class RidgeProbe:
    """Standardized ridge regression to a 0/1 target (sibling form)."""

    def __init__(self, lam=DEFAULT_RIDGE_LAM):
        self.lam = float(lam)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or len(X) == 0 or len(y) != len(X):
            fail(f"ridge fit on bad shapes X={X.shape} y={y.shape}")
        self.mu_ = X.mean(0)
        sd = X.std(0)
        self.sd_ = np.where(sd > 1e-12, sd, 1.0)
        Xn = (X - self.mu_) / self.sd_
        self.ym_ = float(y.mean())
        d = X.shape[1]
        A = Xn.T @ Xn + self.lam * np.eye(d)
        b = Xn.T @ (y - self.ym_)
        try:
            self.w_ = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            self.w_ = np.linalg.lstsq(A, b, rcond=None)[0]
        return self

    def predict(self, X):
        Xn = (np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_
        return self.ym_ + Xn @ self.w_


# -------------------------------------------------------------- grouping --
def _labelled_mask(y):
    y = np.asarray(y)
    if y.dtype.kind in ("i", "u", "f"):
        return np.isfinite(y.astype(np.float64)) & (y >= 0)
    return np.array([str(v) != "" for v in y.tolist()], dtype=bool)


def _class_list(y):
    lab = np.asarray(y)[_labelled_mask(y)]
    return sorted(set(lab.tolist()), key=lambda v: str(v))


def _run_groups(seq, spk, n):
    """Contiguous-run group id: new group where seq or spk changes."""
    groups = np.zeros(n, dtype=np.int64)
    for t in range(1, n):
        new = seq is not None and seq[t] != seq[t - 1]
        new = new or (spk is not None and str(spk[t]) != str(spk[t - 1]))
        groups[t] = groups[t - 1] + (1 if new else 0)
    return groups


def build_lagged(X, y, groups, lag):
    """Pairs (X[t+lag], y[t]) with t and t+lag in the same group.

    Returns (X_lag, y_lag, t_idx). No wrap, no padding: edge frames
    without a partner at this lag are dropped (group boundaries are
    respected exactly, which is the lag-boundary behaviour).
    """
    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)
    n = len(y)
    lag = int(lag)
    ts = [t for t in range(n)
          if 0 <= t + lag < n and groups[t + lag] == groups[t]]
    if not ts:
        return (np.empty((0, X.shape[1] if X.ndim == 2 else 0)), y[:0],
                np.empty(0, dtype=np.int64))
    t_idx = np.asarray(ts, dtype=np.int64)
    return X[t_idx + lag], y[t_idx], t_idx


def spans_to_frame_y(n, starts, ends, labels, where="spans"):
    """Convert (start, end_exclusive, label) spans to frame labels.

    Frames outside every span get the unknown marker (-1 numeric, ""
    for string labels). Overlap / empty / out-of-bounds refuse.
    """
    starts = np.asarray(starts)
    ends = np.asarray(ends)
    labels = np.asarray(labels)
    if not (len(starts) == len(ends) == len(labels)):
        fail(f"{where}: span arrays differ in length "
             f"({len(starts)}/{len(ends)}/{len(labels)})")
    if labels.dtype.kind in ("i", "u"):
        y = np.full(n, -1, dtype=np.int64)
    elif labels.dtype.kind == "f":
        fail(f"{where}: span_y must be int class ids or strings, not float")
    else:
        y = np.full(n, "", dtype=object)
    for s, e, c in zip(starts.tolist(), ends.tolist(), labels.tolist()):
        if int(s) != s or int(e) != e:
            fail(f"{where}: non-integer span bound ({s!r}, {e!r})")
        s, e = int(s), int(e)
        if s < 0 or e > n or s >= e:
            fail(f"{where}: span ({s}, {e}) empty or out of bounds [0, {n}]")
        if y.dtype.kind in ("i", "u"):
            if np.any(y[s:e] >= 0):
                fail(f"{where}: overlapping spans at ({s}, {e})")
        elif np.any(np.array([str(v) != "" for v in y[s:e].tolist()])):
            fail(f"{where}: overlapping spans at ({s}, {e})")
        y[s:e] = c
    return y


def _first_key(files, names):
    for k in names:
        if k in files:
            return k
    return None


# ---------------------------------------------------------------- loading --
def _load_one(path):
    """Load ONE npz (copies out, closes the handle): bounded memory."""
    p = Path(path)
    if not p.is_file():
        fail(f"input npz not found: {path}")
    try:
        dz = np.load(p, allow_pickle=False)
    except Exception as exc:  # unreadable or pickle-required arrays
        fail(f"cannot load {path}: {type(exc).__name__}: {exc}")
    with dz:
        files = list(dz.files)
        xk = _first_key(files, ("X",))
        if xk is None:
            fail(f"{path}: missing required key 'X' (keys: {files})")
        X = np.array(dz[xk], dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            fail(f"{path}: X must be a non-empty 2-D [frames,d] array, "
                 f"got shape {X.shape}")
        if not np.all(np.isfinite(X)):
            fail(f"{path}: X contains non-finite values")
        n = X.shape[0]
        has_y = "y" in files
        has_spans = "spans" in files or _first_key(
            files, ("span_start", "span_y")) is not None
        if has_y == has_spans:
            fail(f"{path}: exactly one of 'y' or spans "
                 f"('spans' | span_start/span_end/span_y) is required "
                 f"(y present={has_y}, spans present={has_spans})")
        if has_y:
            y = np.array(dz["y"])
            if y.ndim != 1 or len(y) != n:
                fail(f"{path}: y must be 1-D with len == n_frames ({n}), "
                     f"got shape {y.shape}")
        else:
            if "spans" in files:
                sp = np.array(dz["spans"])
                if sp.ndim != 2 or sp.shape[1] != 3:
                    fail(f"{path}: spans must be [n_spans,3] "
                         f"(start,end_exclusive,class_id), got {sp.shape}")
                y = spans_to_frame_y(n, sp[:, 0], sp[:, 1], sp[:, 2],
                                     where=f"{path}:spans")
            else:
                for k in ("span_start", "span_end", "span_y"):
                    if k not in files:
                        fail(f"{path}: spans form needs span_start, "
                             f"span_end and span_y (missing {k})")
                y = spans_to_frame_y(n, dz["span_start"], dz["span_end"],
                                     dz["span_y"], where=f"{path}:spans")
        spk = None
        sk = _first_key(files, ("spk", "speaker", "speakers"))
        if sk is not None:
            spk = np.array(dz[sk])
            if spk.ndim != 1 or len(spk) != n:
                fail(f"{path}: {sk} must be 1-D with len == n_frames "
                     f"({n}), got shape {spk.shape}")
        seq = np.zeros(n, dtype=np.int64)
        qk = _first_key(files, ("seq", "seq_id", "item_id"))
        if qk is not None:
            raw = np.array(dz[qk])
            if raw.ndim != 1 or len(raw) != n:
                fail(f"{path}: {qk} must be 1-D with len == n_frames "
                     f"({n}), got shape {raw.shape}")
            _, seq = np.unique(raw, return_inverse=True)
            seq = seq.astype(np.int64)
    return {"path": str(path), "X": X, "y": y, "spk": spk, "seq": seq}


def load_arrays(paths):
    """Sequentially load every input npz (one handle at a time)."""
    if not paths:
        fail("no input npz given")
    parts, have_spk, seq_offset, infos = [], None, 0, []
    for path in paths:
        one = _load_one(path)
        if have_spk is None:
            have_spk = one["spk"] is not None
        elif have_spk != (one["spk"] is not None):
            fail(f"mixed schema: {path} "
                 f"{'has' if one['spk'] is not None else 'lacks'} speaker "
                 f"ids but earlier inputs differ; refusing")
        one["seq"] = one["seq"] + seq_offset
        seq_offset = int(one["seq"].max()) + 1 if len(one["seq"]) else seq_offset
        parts.append(one)
        infos.append({"path": one["path"], "n_frames": int(len(one["y"])),
                      "dim": int(one["X"].shape[1])})
    dims = {i["dim"] for i in infos}
    if len(dims) != 1:
        fail(f"feature dim differs across inputs: {infos}")
    X = np.concatenate([p["X"] for p in parts], axis=0)
    # y dtypes may differ (int vs str) across spans/frame forms: unify
    y = np.concatenate([p["y"] for p in parts])
    seq = np.concatenate([p["seq"] for p in parts])
    spk = (np.concatenate([p["spk"] for p in parts])
           if have_spk else None)
    return X, y, spk, seq, infos


# ------------------------------------------------------------------ split --
def _split_masks(y, spk, seq, mode, seed):
    """Train/test frame masks. Fail-closed on unverifiable splits."""
    n = len(y)
    info = {"requested_mode": mode}
    if mode == "auto":
        if spk is not None:
            mode = "speaker"
        elif seq is not None and len(set(seq.tolist())) >= 2:
            mode = "seq"
        else:
            mode = "frame"
    if mode == "speaker":
        if spk is None:
            fail("speaker split requested but no speaker ids given "
                 "(keys spk/speaker/speakers absent)")
        uniq = sorted(set(str(v) for v in np.asarray(spk).tolist()))
        if len(uniq) < 2:
            fail("speaker-disjoint split impossible: only "
                 f"{len(uniq)} speaker(s) present {uniq}; refusing "
                 "instead of silently splitting frames (pass "
                 "--split-mode seq|frame to choose a weaker split)")
        test_ids = set(uniq[1::2])
        test = np.array([str(v) in test_ids for v in np.asarray(spk).tolist()])
        info.update({"mode": "speaker-disjoint (auto even/odd over sorted "
                             "speakers)" if info["requested_mode"] == "auto"
                     else "speaker-disjoint (even/odd over sorted speakers)",
                     "train_speakers": [s for s in uniq if s not in test_ids],
                     "test_speakers": sorted(test_ids)})
    elif mode == "seq":
        if seq is None:
            fail("seq split requested but no sequence ids available")
        uniq = sorted(set(seq.tolist()))
        if len(uniq) < 2:
            fail("seq-disjoint split impossible: only "
                 f"{len(uniq)} sequence(s) present; refusing")
        test_ids = set(uniq[1::2])
        test = np.array([v in test_ids for v in np.asarray(seq).tolist()])
        info.update({"mode": "seq-disjoint (even/odd over sorted seqs)",
                     "n_train_seqs": len(uniq) - len(test_ids),
                     "n_test_seqs": len(test_ids)})
    elif mode == "frame":
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(n)
        test = np.zeros(n, dtype=bool)
        test[perm[:max(1, n // 5)]] = True
        info.update({"mode": "frame shuffle 80/20 seeded (WEAK: frames "
                             "of one sequence fall on both sides)",
                     "seed": int(seed)})
    else:
        fail(f"unknown split mode {mode!r} (want auto|speaker|seq|frame)")
    train = ~test
    lab = _labelled_mask(y)
    for side, mask in (("train", train), ("test", test)):
        if not np.any(mask & lab):
            fail(f"split produced no labelled {side} frames "
                 f"(mode={info['mode']}); sweep undefined")
    info["n_train_frames"] = int(train.sum())
    info["n_test_frames"] = int(test.sum())
    info["n_train_labelled"] = int((train & lab).sum())
    info["n_test_labelled"] = int((test & lab).sum())
    return train, test, info


def _eligible(ytr, yte, classes, min_support):
    """Classes with pos/neg support >= min_support on BOTH sides."""
    ok, skipped = [], {}
    score_classes = classes[-1:] if len(classes) == 2 else classes
    for c in classes:
        if c not in score_classes:
            skipped[str(c)] = "binary mirror of scored positive class"
            continue
        checks = {
            "train_pos": int(np.sum(ytr == c)),
            "train_neg": int(np.sum(ytr != c)),
            "test_pos": int(np.sum(yte == c)),
            "test_neg": int(np.sum(yte != c)),
        }
        if all(v >= min_support for v in checks.values()):
            ok.append(c)
        else:
            skipped[str(c)] = f"support below --min-support={min_support}: {checks}"
    return ok, skipped


def _bootstrap_ci(scores_by_class, yte, eligible, n_boot, seed):
    """Frame-level bootstrap macro-AUC CI (eligibility fixed)."""
    rng = np.random.default_rng(int(seed) + 4242)
    n = len(yte)
    reps = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, n)
        yb = yte[idx]
        aucs = []
        for c in eligible:
            s = scores_by_class[str(c)][idx]
            a = auc_rank(s[yb == c], s[yb != c])
            if a is not None:
                aucs.append(a)
        if aucs:
            reps.append(float(np.mean(aucs)))
    if not reps:
        return None, None, 0
    return (float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))), \
        float(np.quantile(reps, 0.025)), len(reps)


# ------------------------------------------------------------------ sweep --
def sweep_lags(X, y, spk=None, seq=None, max_lag=DEFAULT_MAX_LAG,
               ridge_lam=DEFAULT_RIDGE_LAM, seed=0, split_mode="auto",
               bootstrap=0, min_support=5, shuffle_labels=False):
    """Full lag sweep on in-memory arrays. Returns a JSON-safe dict.

    Fail-closed (SystemExit) on every degenerate input: nothing here
    returns a silent partial answer. Per-lag ineligibility is recorded
    per lag; only if NO lag yields an AUC does the sweep refuse.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        fail(f"X must be non-empty 2-D [frames,d], got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        fail("X contains non-finite values")
    if y.ndim != 1 or len(y) != len(X):
        fail(f"y must be 1-D with len == n_frames ({len(X)}), "
             f"got shape {y.shape}")
    if spk is not None and (np.asarray(spk).ndim != 1 or len(spk) != len(X)):
        fail(f"spk must be 1-D with len == n_frames ({len(X)})")
    if seq is not None and (np.asarray(seq).ndim != 1 or len(seq) != len(X)):
        fail(f"seq must be 1-D with len == n_frames ({len(X)})")
    if int(max_lag) < 0:
        fail(f"max_lag must be >= 0, got {max_lag}")
    if float(ridge_lam) <= 0:
        fail(f"ridge_lam must be > 0, got {ridge_lam}")
    if int(min_support) < 2:
        fail(f"min_support must be >= 2, got {min_support}")
    if int(bootstrap) < 0:
        fail(f"bootstrap must be >= 0, got {bootstrap}")
    n = len(y)
    if seq is None:
        seq = np.zeros(n, dtype=np.int64)
    seq = np.asarray(seq)
    spk_arr = None if spk is None else np.asarray(spk)
    classes = _class_list(y)
    if len(classes) < 2:
        fail(f"need >= 2 labelled classes, found {classes} "
             f"({int(_labelled_mask(y).sum())} labelled frames of {n})")
    y_use = y.copy()
    if shuffle_labels:
        rng = np.random.default_rng(int(seed) + 777)
        lab_idx = np.where(_labelled_mask(y_use))[0]
        y_use[lab_idx] = y_use[lab_idx][rng.permutation(len(lab_idx))]
    groups = _run_groups(seq, spk_arr, n)
    train_mask, test_mask, split_info = _split_masks(
        y_use, spk_arr, seq, split_mode, seed)
    lag_entries = []
    for lag in range(-int(max_lag), int(max_lag) + 1):
        Xl, yl, t_idx = build_lagged(X, y_use, groups, lag)
        lab = _labelled_mask(yl)
        tr = train_mask[t_idx] & lab
        te = test_mask[t_idx] & lab
        entry = {"lag": int(lag),
                 "n_train_pairs": int(tr.sum()),
                 "n_test_pairs": int(te.sum()),
                 "auc_macro": None, "auc_per_class": {},
                 "excluded_classes": {}, "ci95": None, "lo95": None,
                 "n_bootstrap_reps": 0}
        if tr.sum() == 0 or te.sum() == 0:
            entry["reason"] = ("no labelled pairs on train/test side at "
                               "this lag (edges dropped / sequences "
                               "shorter than |lag|)")
            lag_entries.append(entry)
            continue
        ytr, yte = yl[tr], yl[te]
        eligible, skipped = _eligible(ytr, yte, classes, int(min_support))
        entry["excluded_classes"] = skipped
        if not eligible:
            entry["reason"] = ("no class reaches --min-support on both "
                               "sides at this lag")
            lag_entries.append(entry)
            continue
        scores_by_class, per_class = {}, {}
        for c in eligible:
            probe = RidgeProbe(lam=float(ridge_lam)).fit(
                Xl[tr], (ytr == c).astype(np.float64))
            s = probe.predict(Xl[te])
            scores_by_class[str(c)] = s
            per_class[str(c)] = auc_rank(s[yte == c], s[yte != c])
        entry["auc_per_class"] = per_class
        vals = [v for v in per_class.values() if v is not None]
        entry["auc_macro"] = float(np.mean(vals)) if vals else None
        if entry["auc_macro"] is None:
            entry["reason"] = "all per-class AUCs undefined at this lag"
        elif int(bootstrap) > 0:
            ci, lo, n_rep = _bootstrap_ci(
                scores_by_class, yte, eligible, int(bootstrap), seed)
            entry["ci95"] = list(ci) if ci is not None else None
            entry["lo95"] = lo
            entry["n_bootstrap_reps"] = n_rep
        lag_entries.append(entry)
    scored = [e for e in lag_entries if e["auc_macro"] is not None]
    if not scored:
        fail("no lag in "
             f"[{-int(max_lag)}, +{int(max_lag)}] produced an eligible "
             "broad-class AUC (see per-lag reasons would-be record; "
             "inputs too short / too sparse for the requested sweep)")
    best = max(scored, key=lambda e: (e["auc_macro"], -abs(e["lag"]),
                                      -e["lag"]))
    return {
        "schema": SCHEMA,
        "lag_convention": "lag L pairs X[t+L] with y[t] in-sequence; "
                          "peak at L>0 = features delayed by L frames",
        "config": {"max_lag": int(max_lag), "ridge_lam": float(ridge_lam),
                   "seed": int(seed), "min_support": int(min_support),
                   "bootstrap": int(bootstrap),
                   "shuffle_labels": bool(shuffle_labels),
                   "n_frames": int(n), "dim": int(X.shape[1]),
                   "classes": [str(c) for c in classes]},
        "split": split_info,
        "lags": lag_entries,
        "best_lag": {"lag": int(best["lag"]),
                     "auc_macro": float(best["auc_macro"])},
        "interpretation_limits": [
            "Alignment audit only: a lag peak identifies capture/label "
            "misalignment, not phonetic content; no threshold proposed.",
            "Probe is a linear ridge one-vs-rest per broad class; "
            "chance is 0.5 per class (macro over eligible classes).",
            "Frame-level bootstrap (when enabled) resamples frames, "
            "not speakers/sequences: CIs are optimistic under frame "
            "correlation and are not speaker-generalisation intervals.",
            "Classes below --min-support on either side are excluded "
            "per lag and listed; macro AUCs across lags can therefore "
            "average over different class sets (check excluded_classes).",
        ],
    }


# --------------------------------------------------------------- synthetic --
def make_synthetic(planted_lag=2, seed=0, n_seq=24, T=120, dim=6,
                   n_classes=3):
    """Planted-lag fixture: block labels, features carry the label from
    `planted_lag` frames EARLIER (X[t] encodes y[t-planted_lag]), i.e.
    features are delayed by planted_lag w.r.t. labels and the sweep
    must peak at lag == planted_lag under the module convention.
    Two sequences share each speaker (speaker-disjoint split applies).
    """
    rng = np.random.default_rng(int(seed))
    protos = rng.normal(0.0, 1.6, size=(n_classes, dim))
    Xs, ys, ss, qs = [], [], [], []
    for s in range(n_seq):
        y = np.empty(T, dtype=np.int64)
        t = 0
        while t < T:
            blk = int(rng.integers(8, 17))
            y[t:t + blk] = int(rng.integers(0, n_classes))
            t += blk
        y = y[:T]
        src = np.empty(T, dtype=np.int64)
        for t in range(T):
            k = t - int(planted_lag)
            src[t] = y[0] if k < 0 else (y[-1] if k >= T else y[k])
        Xs.append(protos[src] + rng.normal(0.0, 0.7, size=(T, dim)))
        ys.append(y)
        ss += [f"spk-{s // 2:02d}"] * T
        qs += [s] * T
    return (np.concatenate(Xs), np.concatenate(ys),
            np.array(ss), np.array(qs, dtype=np.int64))


def _lag_auc(result, lag):
    for e in result["lags"]:
        if e["lag"] == lag:
            return e["auc_macro"]
    return None


def run_selftest(seed=0):
    """Planted +2 must peak at +2; shuffled-labels null ~chance."""
    X, y, spk, seq = make_synthetic(planted_lag=2, seed=int(seed))
    planted = sweep_lags(X, y, spk, seq, max_lag=5, seed=int(seed))
    # Null: permute labels within each sequence (destroys alignment,
    # keeps class counts and speaker structure), then same sweep.
    rng = np.random.default_rng(int(seed) + 999)
    y_null = y.copy()
    for s in sorted(set(seq.tolist())):
        idx = np.where(seq == s)[0]
        y_null[idx] = y_null[idx][rng.permutation(len(idx))]
    null = sweep_lags(X, y_null, spk, seq, max_lag=5, seed=int(seed))
    peak, peak_auc = planted["best_lag"]["lag"], planted["best_lag"]["auc_macro"]
    auc0 = _lag_auc(planted, 0)
    null_aucs = [e["auc_macro"] for e in null["lags"]
                 if e["auc_macro"] is not None]
    null_best = max(null_aucs) if null_aucs else None
    null_mean = float(np.mean(null_aucs)) if null_aucs else None
    checks = {
        "peak_at_planted_lag_+2": peak == 2,
        "peak_auc_ge_0.80": peak_auc is not None and peak_auc >= 0.80,
        "lag0_below_peak_by_0.05": (auc0 is not None
                                   and peak_auc - auc0 >= 0.05),
        "null_best_lt_0.65": null_best is not None and null_best < 0.65,
        "null_mean_in_[0.40,0.60]": (null_mean is not None
                                     and 0.40 <= null_mean <= 0.60),
    }
    summary = {
        "selftest": "planted_lag=+2, seed=" + str(int(seed)),
        "planted": {"best_lag": peak, "best_auc_macro": peak_auc,
                    "auc_by_lag": {str(e["lag"]): e["auc_macro"]
                                   for e in planted["lags"]}},
        "null_shuffled_labels": {
            "best_lag": null["best_lag"]["lag"],
            "best_auc_macro": null["best_lag"]["auc_macro"],
            "mean_auc_macro": null_mean,
            "auc_by_lag": {str(e["lag"]): e["auc_macro"]
                           for e in null["lags"]}},
        "checks": checks,
        "pass": bool(all(checks.values())),
    }
    if not summary["pass"]:
        failed = [k for k, v in checks.items() if not v]
        fail(f"SELFTEST FAIL on {failed}: {json.dumps(summary)}")
    return summary


# --------------------------------------------------------------------- CLI --
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="*", help="input npz file(s), "
                    "loaded one at a time (schema in module docstring)")
    ap.add_argument("--out", help="output JSON path (required unless "
                    "--selftest)")
    ap.add_argument("--max-lag", type=int, default=DEFAULT_MAX_LAG,
                    help="sweep lags -max_lag..+max_lag (default 5)")
    ap.add_argument("--ridge-lam", type=float, default=DEFAULT_RIDGE_LAM)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-support", type=int, default=5,
                    help="min per-class pos/neg frames on each side")
    ap.add_argument("--split-mode", default="auto",
                    choices=("auto", "speaker", "seq", "frame"))
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="frame-level bootstrap replicates per lag (0=off)")
    ap.add_argument("--null-shuffle", action="store_true",
                    help="also run a shuffled-labels null sweep")
    ap.add_argument("--selftest", action="store_true",
                    help="run the synthetic planted-lag self-test and exit")
    args = ap.parse_args(argv)
    if args.selftest:
        summary = run_selftest(seed=args.seed)
        print(json.dumps(summary, indent=1))
        print("SELFTEST PASS: planted lag +2 recovered; null at chance")
        return 0
    if not args.inputs:
        fail("no input npz given (or pass --selftest)")
    if not args.out:
        fail("--out is required unless --selftest")
    if args.max_lag < 0:
        fail(f"--max-lag must be >= 0, got {args.max_lag}")
    if args.ridge_lam <= 0:
        fail(f"--ridge-lam must be > 0, got {args.ridge_lam}")
    if args.min_support < 2:
        fail(f"--min-support must be >= 2, got {args.min_support}")
    if args.bootstrap < 0:
        fail(f"--bootstrap must be >= 0, got {args.bootstrap}")
    X, y, spk, seq, infos = load_arrays(args.inputs)
    result = sweep_lags(X, y, spk, seq, max_lag=args.max_lag,
                        ridge_lam=args.ridge_lam, seed=args.seed,
                        split_mode=args.split_mode,
                        bootstrap=args.bootstrap,
                        min_support=args.min_support)
    result["inputs"] = infos
    if args.null_shuffle:
        result["null_shuffle"] = sweep_lags(
            X, y, spk, seq, max_lag=args.max_lag,
            ridge_lam=args.ridge_lam, seed=args.seed,
            split_mode=args.split_mode, bootstrap=0,
            min_support=args.min_support, shuffle_labels=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1, default=str)
    print(f"WROTE {args.out} best_lag={result['best_lag']['lag']:+d} "
          f"auc_macro={result['best_lag']['auc_macro']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())




