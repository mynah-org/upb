#!/usr/bin/env python3
"""Residual-content aux-head screen (EOS_TAXONOMY.md §4.1 + §4.3 amendment).

Tests H_readout on FROZEN free-run captures: does a remaining-content
signal exist in the child's free-run states beyond elapsed time and
acoustic-end cues?

Targets per frame (from oracle `end_frame_by_phone`, recognizer frames
converted to codec frames by //4, mirroring m3_complete_head.py):
  remaining      = #phones whose end codec frame >= t
  remaining_frac = remaining / Lsym      (Lsym = n_phones of the item)
  complete       = 1 if remaining == 0 else 0
Primary contrast (heads TRAINED on it, rem==1 frames excluded):
  complete (0-left) vs >=2-left.
Active-speech contrast (reported, not a gate): 1-2-left vs >=6-left
(both classes are pre-content-end, so post-speech silence is excluded
by construction).

Evaluation is ELAPSED-MATCHED per the §4.3 amendment: pairs only within
(t, Lsym_bin) strata, so a pure clock scores ~0.50. A t-only matched
AUC and the global AUC are reported as sensitivities.

Baselines on every table: clock f(t); clock f(t,Lsym) (static
text-expected-duration proxy, ridge on [t, Lsym, t/Lsym]); VAD-energy
proxy f(Z-energy, t, Lsym) if Z is present (else documented skip);
the raw EOS logit if traces carry it; Z-only ridge/MLP as the
acoustic-ceiling baseline (NOT H_readout confirmation — a plan head
must LIFT OVER the Z ceiling, §4.3.2); a shuffled-target ridge
negative. Genuine plan-readout candidates are the L12 / L20 /
L12+L20 / EOS-tap (z_pre_eos, the exact EOS-head input) heads.

Gates (pre-registered in EOS_TAXONOMY §4.1 as amended §4.3):
  G1 (‡ proposed): best plan head elapsed-matched AUC >= 0.80 with
     utterance-bootstrap lo95 >= 0.75 AND >= best baseline + 0.15
     (best baseline includes the Z ceiling).
  G2a: PT-fit -> AR free-run transfer, carried-arm matched AUC >= 0.75.
  G2b: TF-fit -> free-run, same threshold, DIAGNOSTIC ONLY.
A screen pass is not a serving/controller claim.

Split: speaker-disjoint BY CONSTRUCTION over ALL identity fields the
manifest carries (speaker AND prompt_speaker AND voice — the
m3_complete_head.py:207 gap was keying on speaker only), plus
normalized text when verifiable; disjointness is then re-verified and
recorded (`split_mode` in the output JSON). No hyperparameters are
tuned on the test speakers (fixed ridge lambda / MLP recipe); any
future tuning must be nested inside train speakers (§4.3.4).

Inputs (FREECAP layout, mirroring m3_complete_head.py loading):
  <freecap>/tf/probe/item_*.npz   (Z [steps,batch,d], L12/L20
                                   [steps,batch,d], z_pre_eos [steps,d],
                                   step tags *_steps when present)
  <freecap>/ev/eval_manifest.jsonl, <freecap>/ev/eos_traces.jsonl
  oracle JSON with rows[].nat_align.end_frame_by_phone
numpy only. Fails closed (SystemExit, clear cause) on missing
taps/labels/manifest/traces, count mismatches, or an unverifiable
split. This script reads captures only — it generates nothing.

usage:
  residual_head_screen.py --freecap PT_DIR --oracle ORACLE_PT.json \
      --out OUT.json [--freecap-ar AR_DIR --oracle-ar ORACLE_AR.json] \
      [--freecap-tf TF_DIR --oracle-tf ORACLE_TF.json] \
      [--seed 0] [--n-bootstrap 200] [--ridge-lam 10] \
      [--mlp-hidden 32] [--mlp-epochs 30]
  residual_head_screen.py --freecap PT_DIR --out CENSUS.json \
      --taps-census-only
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SCHEMA = "upb-residual-head-screen/1"
IDENTITY_FIELDS = ("speaker", "prompt_speaker", "voice", "prompt_voice")
# canonical tap name -> keys in item["taps"] (loader maps the npz key
# z_pre_eos to canonical "EOS", the EOS-head input)
TAP_KEYS = {
    "Z": ("Z",),
    "Zw": ("Zw",),
    "L12": ("L12",),
    "L20": ("L20",),
    "L12+L20": ("L12", "L20"),
    "EOS": ("EOS",),
}
PLAN_TAPS = ("L12", "L20", "L12+L20", "EOS")
ALL_TAPS = ("Z", "Zw", "L12", "L20", "L12+L20", "EOS")
G1_AUC_MIN, G1_LO95_MIN, G1_MARGIN = 0.80, 0.75, 0.15
G2_AUC_MIN = 0.75
CODEC_DIV = 4  # recognizer 50 Hz frames -> codec 12.5 fps (m3_complete_head)


def fail(msg):
    raise SystemExit(f"residual_head_screen: FAIL-CLOSED: {msg}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- AUC --
def auc_q(pos, neg):
    """Rank AUC with tie-averaged ranks (sibling form)."""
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


def _finite(scores, mask):
    s = np.asarray(scores, dtype=np.float64)[mask]
    return s[np.isfinite(s)]


def global_auc(scores, pos_mask, neg_mask):
    return auc_q(_finite(scores, pos_mask), _finite(scores, neg_mask))


def group_frames(pos_mask, neg_mask, strata):
    """Frame-index groups sharing a stratum key (pos|neg frames only)."""
    groups = defaultdict(list)
    idx = np.where(np.asarray(pos_mask) | np.asarray(neg_mask))[0]
    for i in idx:
        groups[strata[i]].append(int(i))
    return [np.asarray(v, dtype=np.int64) for v in groups.values()]


def matched_auc(scores, pos_mask, groups):
    """Pair-weighted mean of within-stratum AUCs.

    A pair contributes only inside its stratum, so a score that is a
    pure function of the stratum variables (e.g. a clock inside
    (t, Lsym) strata) scores 0.50 by construction.
    Returns (auc|None, n_pairs, n_strata_used, n_pos_used, n_neg_used).
    """
    scores = np.asarray(scores, dtype=np.float64)
    aucs, wts, n_pairs, n_pos, n_neg, used = [], [], 0, 0, 0, 0
    for idx in groups:
        p = idx[pos_mask[idx]]
        n = idx[~pos_mask[idx]]
        ps = scores[p][np.isfinite(scores[p])]
        ns = scores[n][np.isfinite(scores[n])]
        if not len(ps) or not len(ns):
            continue
        a = auc_q(ps, ns)
        if a is None:
            continue
        aucs.append(a)
        w = len(ps) * len(ns)
        wts.append(w)
        n_pairs += int(w)
        n_pos += len(ps)
        n_neg += len(ns)
        used += 1
    if not aucs:
        return None, 0, 0, 0, 0
    return float(np.average(aucs, weights=wts)), n_pairs, used, n_pos, n_neg


# -------------------------------------------------------------- models --
class Ridge:
    """Standardized ridge regression to a 0/1 (or fraction) target."""

    def __init__(self, lam=10.0):
        self.lam = float(lam)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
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


class NumpyMLP:
    """Small 1-hidden-layer MLP, numpy minibatch Adam, fixed seed."""

    def __init__(self, hidden=32, epochs=30, lr=1e-3, batch=512,
                 weight_decay=1e-4, seed=0):
        self.hidden, self.epochs, self.lr = int(hidden), int(epochs), float(lr)
        self.batch, self.wd, self.seed = int(batch), float(weight_decay), int(seed)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_ = np.where(self.sd_ > 1e-12, self.sd_, 1.0)
        Xn = np.clip((X - self.mu_) / self.sd_, -10, 10).astype(np.float32)
        yt = y.astype(np.float32)
        rng = np.random.default_rng(self.seed)
        din = Xn.shape[1]
        p = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
        params = {
            "W1": (rng.normal(0, np.sqrt(2.0 / din), (din, self.hidden))
                   .astype(np.float32)),
            "b1": np.zeros(self.hidden, dtype=np.float32),
            "W2": (rng.normal(0, np.sqrt(2.0 / self.hidden),
                              (self.hidden, 1)).astype(np.float32)),
            "b2": np.array([p], dtype=np.float32),  # MSE output init = target mean (Neon fix)
        }
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        step = 0
        n = len(Xn)
        for _ep in range(self.epochs):
            perm = rng.permutation(n)
            for s0 in range(0, n, self.batch):
                idx = perm[s0:s0 + self.batch]
                xb, yb = Xn[idx], yt[idx]
                h_pre = xb @ params["W1"] + params["b1"]
                h = np.maximum(h_pre, 0)
                out = (h @ params["W2"] + params["b2"]).ravel()
                err = out - yb
                g_out = (2.0 / len(idx)) * err[:, None].astype(np.float32)
                grads = {
                    "W2": h.T @ g_out + self.wd * params["W2"],
                    "b2": g_out.sum(0),
                    "W1": None, "b1": None,
                }
                gh = (g_out @ params["W2"].T) * (h_pre > 0)
                grads["W1"] = xb.T @ gh + self.wd * params["W1"]
                grads["b1"] = gh.sum(0)
                step += 1
                for k in params:
                    m[k] = 0.9 * m[k] + 0.1 * grads[k]
                    v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                    mh = m[k] / (1 - 0.9 ** step)
                    vh = v[k] / (1 - 0.999 ** step)
                    params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
        self.params_ = params
        return self

    def predict(self, X):
        Xn = np.clip((np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_,
                     -10, 10).astype(np.float32)
        h = np.maximum(Xn @ self.params_["W1"] + self.params_["b1"], 0)
        return (h @ self.params_["W2"] + self.params_["b2"]).ravel().astype(np.float64)


# --------------------------------------------------------------- panel --
def _windowed_z(Z):
    """Causal windowed-Z acoustic ceiling features (Neon fix): single-frame Z
    cannot see trailing-silence duration; [Z_t, mean5, std5, mean9] can.
    Windows are trailing-only (causal)."""
    Z = Z.astype(np.float64)
    T = Z.shape[0]
    idx = np.arange(T)

    def _csq(A):
        return np.vstack([np.zeros((1, A.shape[1])), np.cumsum(A, axis=0)])

    cs, cs2 = _csq(Z), _csq(Z * Z)

    def wmean(w):
        lo = np.maximum(idx - w + 1, 0)
        return (cs[idx + 1] - cs[lo]) / (idx + 1 - lo)[:, None]

    def wstd(w):
        lo = np.maximum(idx - w + 1, 0)
        n = (idx + 1 - lo)[:, None]
        m = (cs[idx + 1] - cs[lo]) / n
        return np.sqrt(np.maximum((cs2[idx + 1] - cs2[lo]) / n - m * m, 0.0))

    return np.concatenate([Z, wmean(5), wstd(5), wmean(9)],
                          axis=1).astype(np.float32)


def load_panel(freecap_dir, oracle_path, label):
    """Load one FREECAP-style panel (mirrors m3_complete_head.py order:
    sorted tf/probe/item_*.npz zipped positionally with
    ev/eos_traces.jsonl rows, manifest keyed by filename, oracle rows
    keyed by filename). Step-tagged taps are intersected on their
    *_steps tags (freecap_eval.load_free form); untagged taps fall
    back to positional truncation. Counts must match exactly.
    """
    freecap_dir, oracle_path = str(freecap_dir), str(oracle_path)
    man_p = os.path.join(freecap_dir, "ev", "eval_manifest.jsonl")
    tr_p = os.path.join(freecap_dir, "ev", "eos_traces.jsonl")
    if not os.path.isfile(man_p):
        fail(f"[{label}] manifest missing: {man_p}")
    if not os.path.isfile(tr_p):
        fail(f"[{label}] eos_traces missing (npz->filename map): {tr_p}")
    if not os.path.isfile(oracle_path):
        fail(f"[{label}] oracle JSON missing: {oracle_path}")
    man = {}
    for line in open(man_p):
        if line.strip():
            r = json.loads(line)
            if r.get("filename"):
                man[r["filename"]] = r
    traces = [json.loads(l) for l in open(tr_p) if l.strip()]
    npzs = sorted(glob.glob(os.path.join(freecap_dir, "tf", "probe", "item_*.npz")))
    if not npzs:
        fail(f"[{label}] no captures: {freecap_dir}/tf/probe/item_*.npz")
    if len(npzs) != len(traces):
        fail(f"[{label}] npz/traces count mismatch: {len(npzs)} npz vs "
             f"{len(traces)} trace rows (alignment unverifiable)")
    oracle = json.load(open(oracle_path))
    orows = oracle["rows"] if isinstance(oracle, dict) else oracle
    if not isinstance(orows, list) or not orows:
        fail(f"[{label}] oracle JSON has no rows list: {oracle_path}")
    orow = {r["filename"]: r for r in orows if r.get("filename")}

    items, excluded = [], []
    census_keys, census_shapes = Counter(), {}
    eos_len_mismatch = 0
    for i, p in enumerate(npzs):
        fn = traces[i].get("filename")
        dz = np.load(p)
        for k in dz.files:
            census_keys[k] += 1
            census_shapes.setdefault(k, list(dz[k].shape))
        if fn is None:
            excluded.append({"npz": os.path.basename(p), "reason": "trace row has no filename"})
            continue
        row = man.get(fn)
        if row is None:
            excluded.append({"filename": fn, "reason": "not in eval_manifest"})
            continue
        o = orow.get(fn)
        if o is None:
            excluded.append({"filename": fn, "reason": "not in oracle JSON"})
            continue
        align = o.get("nat_align") or {}
        ends_raw = align.get("end_frame_by_phone") or o.get("end_frame_by_phone") or {}
        if not ends_raw:
            excluded.append({"filename": fn, "reason": "no end_frame_by_phone in oracle row"})
            continue
        try:
            ends_rec = {int(k): int(v) for k, v in ends_raw.items()}
        except (TypeError, ValueError):
            excluded.append({"filename": fn, "reason": "end_frame_by_phone not int->int"})
            continue
        # common capture steps across present taps
        step_sets = {}
        for key in ("z_pre_eos", "Z", "L12", "L20"):
            sk = "z_steps" if key == "z_pre_eos" else f"{key}_steps"
            if key in dz.files and sk in dz.files:
                step_sets[key] = [int(s) for s in dz[sk]]
        present_keys = [k for k in ("z_pre_eos", "Z", "L12", "L20")
                        if k in dz.files]
        mixed_steps = bool(step_sets) and any(
            (("z_steps" if k == "z_pre_eos" else f"{k}_steps") not in dz.files)
            for k in present_keys)
        if mixed_steps:
            excluded.append({"filename": fn,
                             "reason": "mixed step-tagged/untagged taps; "
                                       "positional alignment unverifiable"})
            continue
        if step_sets:
            common = set.intersection(*[set(v) for v in step_sets.values()])
            common = sorted(common)
            if not common:
                excluded.append({"filename": fn, "reason": "no common capture steps across taps"})
                continue
        else:
            lens = [len(dz[k]) for k in ("z_pre_eos", "Z", "L12", "L20") if k in dz.files]
            if not lens:
                excluded.append({"filename": fn, "reason": "npz has none of Z/z_pre_eos/L12/L20"})
                continue
            common = list(range(min(lens)))
        T = len(common)
        if T < 4:
            excluded.append({"filename": fn, "reason": f"only {T} common frames"})
            continue
        taps = {}
        for canon, npz_key in (("Z", "Z"), ("L12", "L12"), ("L20", "L20"),
                               ("EOS", "z_pre_eos")):
            if npz_key not in dz.files:
                continue
            if npz_key in step_sets:
                pos = {s: j for j, s in enumerate(step_sets[npz_key])}
                rows = [pos[s] for s in common]
            else:
                rows = common
            arr = dz[npz_key]
            sel = arr[rows].astype(np.float32)
            if sel.ndim == 3:
                sel = sel[:, 0, :]
            elif sel.ndim != 2:
                fail(f"[{label}] {fn} tap {npz_key} ndim {sel.ndim} shape {arr.shape}")
            taps[canon] = sel
        if "Z" in taps:
            taps["Zw"] = _windowed_z(taps["Z"])
        if not taps:
            excluded.append({"filename": fn, "reason": "no usable taps after step intersection"})
            continue
        # targets from oracle alignment spans
        ends_codec = np.array(sorted(int(v) // CODEC_DIV for v in ends_rec.values()),
                              dtype=np.int64)
        t_arr = np.asarray(common, dtype=np.int64)  # actual capture steps, not positional (Neon fix)
        remaining = (len(ends_codec)
                     - np.searchsorted(ends_codec, t_arr, side="left")).astype(np.int64)
        lsym = int(align.get("n_phones") or len(ends_rec))
        lsym = max(lsym, len(ends_rec))
        if align.get("reached_idx") is not None and lsym:
            coverage = (int(align["reached_idx"]) + 1) / lsym
        else:
            coverage = len(ends_rec) / lsym if lsym else 0.0
        eos_raw = traces[i].get("eos")
        eos = None
        if isinstance(eos_raw, list) and eos_raw:
            eos = np.full(T, np.nan, dtype=np.float64)
            m = min(T, len(eos_raw))
            eos[:m] = np.asarray(eos_raw[:m], dtype=np.float64)
            if len(eos_raw) != T:
                eos_len_mismatch += 1
        spk = {f: (str(row[f]) if row.get(f) not in (None, "") else None)
               for f in IDENTITY_FIELDS}
        text = " ".join(str(row.get("text") or row.get("ipa") or "").split()).lower()
        items.append({
            "filename": fn, "speaker_fields": spk, "text": text,
            "taps": taps, "eos": eos, "remaining": remaining,
            "frac": remaining / max(lsym, 1), "lsym": lsym,
            "coverage": float(coverage), "T": T, "t": t_arr,
        })
    if not items:
        fail(f"[{label}] zero usable items (excluded={len(excluded)}); "
             f"first exclusions: {excluded[:3]}")
    panel = {
        "label": label, "dir": freecap_dir, "oracle": oracle_path,
        "items": items, "excluded": excluded,
        "n_npz": len(npzs), "n_traces": len(traces),
        "npz_key_counts": dict(census_keys), "npz_example_shapes": census_shapes,
        "eos_len_mismatch_items": eos_len_mismatch,
        "hashes": {"oracle": sha256_file(oracle_path), "manifest": sha256_file(man_p),
                   "traces": sha256_file(tr_p)},
    }
    return panel


def panel_tap_census(panel):
    """Universal taps (present in every item) and per-tap item counts."""
    counts = Counter()
    for it in panel["items"]:
        for tap in ALL_TAPS:
            if all(k in it["taps"] for k in TAP_KEYS[tap]):
                counts[tap] += 1
    n = len(panel["items"])
    return {
        "n_items": n,
        "item_counts": {tap: int(counts.get(tap, 0)) for tap in ALL_TAPS},
        "universal": [tap for tap in ALL_TAPS if counts.get(tap, 0) == n],
        "npz_key_counts": panel["npz_key_counts"],
        "npz_example_shapes": panel["npz_example_shapes"],
    }


# ---------------------------------------------------------------- split --
def build_disjoint_split(items, allow_weak=False):
    """Deterministic speaker+text component split.

    Union-find over items sharing ANY present identity-field value
    (speaker, prompt_speaker, voice, prompt_voice) or the same
    normalized text (when text is verifiable). Whole components go
    to one side, greedily balancing item counts. Disjointness on
    every field is re-verified before returning.
    """
    n = len(items)
    fields = [f for f in IDENTITY_FIELDS
              if any(it["speaker_fields"].get(f) for it in items)]
    n_text = sum(1 for it in items if it["text"])
    text_verifiable = n_text >= max(2, n // 2)
    if not fields and not allow_weak:
        fail("manifest carries no speaker/prompt_speaker/voice field on any "
             "item; speaker-disjoint split unverifiable (refusing — pass "
             "--allow-weak-split only for a knowingly weaker item split)")
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    def union_by(keyfn):
        seen = {}
        for i, it in enumerate(items):
            k = keyfn(it)
            if k is None:
                continue
            if k in seen:
                union(seen[k], i)
            else:
                seen[k] = i

    for f in fields:
        union_by(lambda it, f=f: it["speaker_fields"].get(f))
    if text_verifiable:
        union_by(lambda it: it["text"] or None)
    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    comp_list = sorted(comps.values(),
                       key=lambda idxs: (-len(idxs), items[idxs[0]]["filename"]))
    train_idx, test_idx = [], []
    for idxs in comp_list:
        if len(train_idx) <= len(test_idx):
            train_idx.extend(idxs)
        else:
            test_idx.extend(idxs)
    if len(train_idx) < 2 or len(test_idx) < 2:
        fail(f"split degenerate: train={len(train_idx)} test={len(test_idx)} "
             f"items from {len(comp_list)} component(s)")
    def values(idxs, f):
        return {items[i]["speaker_fields"].get(f) for i in idxs} - {None}
    for f in fields:
        overlap = values(train_idx, f) & values(test_idx, f)
        if overlap:
            fail(f"split NOT {f}-disjoint despite construction: {sorted(overlap)[:5]}")
    tr_texts = {items[i]["text"] for i in train_idx if items[i]["text"]}
    te_texts = {items[i]["text"] for i in test_idx if items[i]["text"]}
    text_overlap = sorted(tr_texts & te_texts)
    train_items = [items[i] for i in sorted(train_idx)]
    test_items = [items[i] for i in sorted(test_idx)]
    if fields:
        mode = ("component-disjoint on " + "+".join(fields)
                + ("+text" if text_verifiable else " (text unverifiable)")
                + f"; n_components={len(comp_list)}")
    else:
        mode = ("WEAK item split (no identity fields; --allow-weak-split); "
                "speaker-disjointness NOT claimed")
    info = {
        "split_mode": mode,
        "identity_fields": fields,
        "text_verifiable": bool(text_verifiable),
        "text_disjoint": (not text_overlap) if text_verifiable else None,
        "text_overlap_n": len(text_overlap),
        "text_overlap_examples": text_overlap[:10],
        "n_components": len(comp_list),
        "train_items": len(train_items), "test_items": len(test_items),
        "train_frames": int(sum(it["T"] for it in train_items)),
        "test_frames": int(sum(it["T"] for it in test_items)),
        "train_values": {f: sorted(values(train_idx, f)) for f in fields},
        "test_values": {f: sorted(values(test_idx, f)) for f in fields},
    }
    return train_items, test_items, info


# -------------------------------------------------------------- stacking --
def tap_matrix(items, tap):
    parts = []
    for it in items:
        parts.append(np.concatenate([it["taps"][k] for k in TAP_KEYS[tap]], axis=1))
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 0))


def stack_frames(items):
    """Per-frame arrays concatenated in item order (must match tap_matrix)."""
    def cat(key):
        return np.concatenate([it[key] for it in items]) if items else np.zeros(0)
    rem = cat("remaining").astype(np.int64)
    t = cat("t").astype(np.int64)
    lsym = np.concatenate([np.full(it["T"], it["lsym"], dtype=np.int64)
                           for it in items]) if items else np.zeros(0, dtype=np.int64)
    item_local = np.concatenate([np.full(it["T"], j, dtype=np.int64)
                                 for j, it in enumerate(items)]) \
        if items else np.zeros(0, dtype=np.int64)
    cov = np.concatenate([np.full(it["T"], it["coverage"]) for it in items]) \
        if items else np.zeros(0)
    return {"rem": rem, "frac": cat("frac"), "t": t, "lsym": lsym,
            "item": item_local, "coverage": cov}


def lsym_bins(items):
    """Item index -> Lsym bin. Exact values if <=5 distinct, else
    quantile bins over items (edges from Lsym only, no labels)."""
    vals = np.array([it["lsym"] for it in items], dtype=np.float64)
    uniq = sorted(set(vals.tolist()))
    if len(uniq) <= 5:
        edges = uniq
        return {j: uniq.index(v) for j, v in enumerate(vals)}, \
            {"mode": "exact_lsym", "values": [int(u) for u in uniq]}
    qs = np.unique(np.quantile(vals, [0.2, 0.4, 0.6, 0.8]))
    edges = [float(q) for q in qs]
    assign = {}
    for j, v in enumerate(vals):
        assign[j] = int(np.sum(v > np.asarray(edges))) if edges else 0
    return assign, {"mode": "quantile5", "inner_edges": edges}


def add_bin_frame(data, items):
    assign, info = lsym_bins(items)
    data = dict(data)
    data["bin"] = np.array([assign[int(i)] for i in data["item"]], dtype=np.int64)
    return data, info


# ------------------------------------------------------------------ fit --
def arm_seed(cfg_seed, tap, kind):
    return int(cfg_seed * 1000003 + zlib.crc32(f"{tap}|{kind}".encode()) % 100000)


def fit_head(items, tap, kind, cfg, target="binary", shuffle_rng=None):
    """Fit one head on `items`. Returns (model, dim) or (None, reason)."""
    X = tap_matrix(items, tap)
    if X.shape[0] == 0 or X.shape[1] == 0:
        return None, f"tap {tap} absent/empty"
    data = stack_frames(items)
    if target == "binary":
        keep = data["rem"] != 1  # primary contrast excludes rem==1
        y = (data["rem"][keep] == 0).astype(np.float64)
        Xk = X[keep]
        if len(set(y.tolist())) < 2:
            return None, "binary target single-class on train frames"
    else:
        keep = np.ones(len(data["rem"]), dtype=bool)
        y = data["frac"].astype(np.float64)
        Xk = X
    if shuffle_rng is not None:
        y = y[shuffle_rng.permutation(len(y))]
    if kind == "ridge":
        model = Ridge(lam=cfg["ridge_lam"]).fit(Xk, y)
    elif kind == "mlp":
        model = NumpyMLP(hidden=cfg["mlp_hidden"], epochs=cfg["mlp_epochs"],
                         seed=arm_seed(cfg["seed"], tap, kind)).fit(Xk, y)
    else:
        fail(f"unknown head kind {kind!r}")
    return model, int(X.shape[1])


def predict_items(model, items, tap):
    return model.predict(tap_matrix(items, tap))


# ------------------------------------------------------------ evaluation --
def _contrast_masks(data):
    rem = data["rem"]
    return {
        "primary_0_vs_ge2": (rem == 0, rem >= 2),
        "active_1to2_vs_ge6": ((rem >= 1) & (rem <= 2), rem >= 6),
    }


def evaluate_scores(scores_by_arm, data, frame_idx=None):
    """Per-arm global/matched AUCs for both contrasts.

    `data` columns are already restricted to the evaluated frames when
    frame_idx is given (bootstrap resamples pass restricted arrays and
    restricted scores directly, frame_idx unused there).
    """
    rem, t, binn = data["rem"], data["t"], data["bin"]
    strata_tl = list(zip(t.tolist(), binn.tolist()))
    strata_t = t.tolist()
    out = {}
    for arm, scores in scores_by_arm.items():
        entry = {}
        for cname, (pos, neg) in _contrast_masks(data).items():
            g_tl_m = matched_auc(scores, pos, group_frames(pos, neg, strata_tl))
            g_t_m = matched_auc(scores, pos, group_frames(pos, neg, strata_t))
            entry[cname] = {
                "auc_global": global_auc(scores, pos, neg),
                "auc_matched_t_lsym": g_tl_m[0],
                "matched_t_lsym_n_pairs": g_tl_m[1],
                "matched_t_lsym_n_strata": g_tl_m[2],
                "matched_t_lsym_n_pos": g_tl_m[3],
                "matched_t_lsym_n_neg": g_tl_m[4],
                "auc_matched_t_only": g_t_m[0],
                "matched_t_only_n_pairs": g_t_m[1],
                "n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
            }
        out[arm] = entry
    return out


def bootstrap_cis(scores_by_arm, data, items, cfg):
    """Utterance-level (item cluster) bootstrap CIs over test items."""
    n_boot = int(cfg["n_bootstrap"])
    result = {arm: {"primary_0_vs_ge2": {}, "active_1to2_vs_ge6": {}}
              for arm in scores_by_arm}
    if n_boot <= 0:
        return result
    rng = np.random.default_rng(int(cfg["seed"]) + 777)
    by_item = [np.where(data["item"] == j)[0] for j in range(len(items))]
    samples = {arm: {"primary_0_vs_ge2": {"auc_matched_t_lsym": [],
                                          "auc_global": []},
                     "active_1to2_vs_ge6": {"auc_matched_t_lsym": []}}
               for arm in scores_by_arm}
    keys = ["rem", "frac", "t", "lsym", "item", "coverage", "bin"]
    for _ in range(n_boot):
        draws = rng.integers(0, len(items), len(items))
        fidx = np.concatenate([by_item[d] for d in draws])
        sub = {k: data[k][fidx] for k in keys}
        sub_scores = {a: s[fidx] for a, s in scores_by_arm.items()}
        ev = evaluate_scores(sub_scores, sub)
        for arm in scores_by_arm:
            samples[arm]["primary_0_vs_ge2"]["auc_matched_t_lsym"].append(
                ev[arm]["primary_0_vs_ge2"]["auc_matched_t_lsym"])
            samples[arm]["primary_0_vs_ge2"]["auc_global"].append(
                ev[arm]["primary_0_vs_ge2"]["auc_global"])
            samples[arm]["active_1to2_vs_ge6"]["auc_matched_t_lsym"].append(
                ev[arm]["active_1to2_vs_ge6"]["auc_matched_t_lsym"])
    for arm in scores_by_arm:
        for cname, metrics in samples[arm].items():
            for metric, vals in metrics.items():
                good = [v for v in vals if v is not None]
                if good:
                    result[arm][cname][metric + "_ci95"] = [
                        float(np.quantile(good, 0.025)),
                        float(np.quantile(good, 0.975))]
                    result[arm][cname][metric + "_lo95"] = float(
                        np.quantile(good, 0.025))
                else:
                    result[arm][cname][metric + "_ci95"] = [None, None]
                    result[arm][cname][metric + "_lo95"] = None
    return result


def clock_features(data):
    t = data["t"].astype(np.float64)
    lsym = np.maximum(data["lsym"].astype(np.float64), 1.0)
    return np.column_stack([t, lsym, t / lsym])


def z_energy(items):
    """Per-frame ||Z_t|| (conditional row already taken at load)."""
    if not items or "Z" not in items[0]["taps"]:
        return None
    return np.concatenate([np.linalg.norm(it["taps"]["Z"].astype(np.float64),
                                           axis=1) for it in items])


def fit_baselines(train_items, test_items, cfg, z_available):
    """Clock / VAD fitted baselines + raw scores on test items.
    Returns (scores_by_arm, dims_by_arm, skipped_reasons)."""
    scores, dims, skipped = {}, {}, {}
    tr, te = stack_frames(train_items), None
    # clock f(t) raw
    te_data = stack_frames(test_items)
    scores["clock_t_raw"] = te_data["t"].astype(np.float64)
    dims["clock_t_raw"] = 1
    ytr = (tr["rem"][tr["rem"] != 1] == 0).astype(np.float64)
    m = Ridge(lam=cfg["ridge_lam"]).fit(
        clock_features(tr)[tr["rem"] != 1], ytr)
    scores["clock_t_lsym"] = m.predict(clock_features(te_data))
    dims["clock_t_lsym"] = 3
    # MLP clock baseline (Neon fix): completion boundary t > a*Lsym+b is
    # non-linear; ridge-only baselines understate the clock shortcut.
    mm = NumpyMLP(hidden=cfg["mlp_hidden"], epochs=cfg["mlp_epochs"],
                  seed=int(cfg["seed"]) + 17).fit(
        clock_features(tr)[tr["rem"] != 1], ytr)
    scores["clock_t_lsym|mlp"] = mm.predict(clock_features(te_data))
    dims["clock_t_lsym|mlp"] = 3
    if z_available:
        etr = z_energy(train_items)
        vad_tr = np.column_stack([etr, tr["t"], tr["lsym"]])
        mv = Ridge(lam=cfg["ridge_lam"]).fit(vad_tr[tr["rem"] != 1], ytr)
        vad_te = np.column_stack([z_energy(test_items), te_data["t"],
                                  te_data["lsym"]])
        scores["vad_energy_clock"] = mv.predict(vad_te)
        dims["vad_energy_clock"] = 3
        mvm = NumpyMLP(hidden=cfg["mlp_hidden"], epochs=cfg["mlp_epochs"],
                       seed=int(cfg["seed"]) + 19).fit(vad_tr[tr["rem"] != 1], ytr)
        scores["vad_energy_clock|mlp"] = mvm.predict(vad_te)
        dims["vad_energy_clock|mlp"] = 3
    else:
        skipped["vad_energy_clock"] = "Z absent; no energy proxy computable from npz"
    if test_items and all(it["eos"] is not None for it in test_items):
        scores["eos_logit_raw"] = np.concatenate([it["eos"] for it in test_items])
        dims["eos_logit_raw"] = 1
    else:
        skipped["eos_logit_raw"] = ("eos traces missing/short on >=1 test item; "
                                    "see panel eos_len_mismatch_items")
    return scores, dims, skipped


def universal_taps(items):
    out = []
    for tap in ALL_TAPS:
        if items and all(all(k in it["taps"] for k in TAP_KEYS[tap])
                         for it in items):
            out.append(tap)
    return out


def fit_all_heads(train_items, taps, cfg):
    models, skipped = {}, {}
    for tap in taps:
        for kind in ("ridge", "mlp"):
            arm = f"{tap}|{kind}"
            model, info = fit_head(train_items, tap, kind, cfg)
            if model is None:
                skipped[arm] = info
            else:
                models[arm] = (model, tap, info)
    return models, skipped


def score_all_heads(models, test_items):
    scores, dims = {}, {}
    for arm, (model, tap, dim) in models.items():
        scores[arm] = predict_items(model, test_items, tap)
        dims[arm] = dim
    return scores, dims


def evaluate_panel(train_items, test_items, cfg, taps,
                   extra_baselines=True, shuffle_tap=None):
    """Fit on train_items, evaluate on test_items. Returns block dict.

    Primary contrasts use coverage-complete items only (Neon fix): on a
    prematurely truncated item, `remaining` reaches 0 at the last ALIGNED
    phone while unspoken phones remain — labeling truncated silence
    "complete" trains/scores an acoustic-cessation detector, not content.
    """
    train_items = [it for it in train_items if it["coverage"] >= 0.999]
    test_items = [it for it in test_items if it["coverage"] >= 0.999]
    if not train_items or not test_items:
        fail("no coverage-complete (>=0.999) items on train/test side; "
             "primary contrasts undefined (truncated items excluded)")
    models, skipped = fit_all_heads(train_items, taps, cfg)
    if not models:
        fail(f"no head could be fitted on taps={taps}: {skipped}")
    scores, dims = score_all_heads(models, test_items)
    if extra_baselines:
        bscores, bdims, bskip = fit_baselines(
            train_items, test_items, cfg, z_available=("Z" in taps))
        scores.update(bscores)
        dims.update(bdims)
        skipped.update(bskip)
    if shuffle_tap is not None and shuffle_tap in taps:
        rng = np.random.default_rng(int(cfg["seed"]) + 999)
        smodel, sdim = fit_head(train_items, shuffle_tap, "ridge", cfg,
                                shuffle_rng=rng)
        if smodel is not None:
            arm = f"shuffled|{shuffle_tap}|ridge"
            scores[arm] = predict_items(smodel, test_items, shuffle_tap)
            dims[arm] = sdim
    data_raw = stack_frames(test_items)
    data, bin_info = add_bin_frame(data_raw, test_items)
    metrics = evaluate_scores(scores, data)
    cis = bootstrap_cis(scores, data, test_items, cfg)
    for arm in metrics:
        for cname in metrics[arm]:
            metrics[arm][cname].update(cis.get(arm, {}).get(cname, {}))
        metrics[arm]["dim"] = dims.get(arm)
        metrics[arm]["kind"] = ("baseline" if arm.split("|")[0] in (
            "clock_t_raw", "clock_t_lsym", "vad_energy_clock", "eos_logit_raw")
            or arm.startswith("Z|") or arm.startswith("Zw|")
            or arm.startswith("shuffled|")
            else "plan_head")
    return {"arms": metrics, "scores": scores, "data": data,
            "bin_info": bin_info, "skipped": skipped, "models": models}


def best_arm(block, tap_pred, contrast="primary_0_vs_ge2",
             metric="auc_matched_t_lsym"):
    best, best_val = None, None
    for arm, entry in block["arms"].items():
        tap = arm.split("|")[0]
        if not tap_pred(tap, arm):
            continue
        v = entry[contrast].get(metric)
        if v is not None and (best_val is None or v > best_val):
            best, best_val = arm, v
    return best, best_val


def regression_block(train_items, test_items, taps, cfg):
    out = {}
    data_raw = stack_frames(test_items)
    data, _ = add_bin_frame(data_raw, test_items)
    for tap in taps:
        model, dim = fit_head(train_items, tap, "ridge", cfg, target="frac")
        if model is None:
            out[tap] = {"skipped": dim}
            continue
        pred = predict_items(model, test_items, tap)
        y = data["frac"]
        r = float(np.corrcoef(pred, y)[0, 1]) if pred.std() > 0 and y.std() > 0 else None
        ev = evaluate_scores({f"{tap}|frac_ridge": -pred}, data)
        out[tap] = {
            "dim": dim, "pearson_r_pred_vs_remaining_frac": r,
            "mae": float(np.mean(np.abs(pred - y))),
            "neg_pred_primary": ev[f"{tap}|frac_ridge"]["primary_0_vs_ge2"],
        }
    return out


def coverage_sensitivity(block, best_plan_arm, best_base_arm):
    """Recompute primary metrics on coverage==1.0 test items only."""
    data, scores = block["data"], block["scores"]
    keep = data["coverage"] >= 0.999
    n_items = len(set(data["item"][keep].tolist())) if keep.any() else 0
    arms = [a for a in (best_plan_arm, best_base_arm) if a]
    if not arms or n_items < 2 or not keep.any():
        return {"note": "insufficient coverage-complete test items",
                "n_items": int(n_items)}
    sub = {k: v[keep] for k, v in data.items()}
    sub_scores = {a: scores[a][keep] for a in arms}
    ev = evaluate_scores(sub_scores, sub)
    return {"n_items": int(n_items), "n_frames": int(keep.sum()),
            "arms": {a: ev[a]["primary_0_vs_ge2"] for a in arms}}


BASELINE_ARM_NAMES = ("clock_t_raw", "clock_t_lsym", "vad_energy_clock",
                      "eos_logit_raw")


def is_baseline_arm(tap, arm):
    return arm.split("|")[0] in BASELINE_ARM_NAMES or tap in ("Z", "Zw")


def gate_g1(primary_block):
    plan_arm, plan_auc = best_arm(
        primary_block, lambda tap, arm: tap in PLAN_TAPS)
    def is_baseline(tap, arm):
        return is_baseline_arm(tap, arm)
    base_arm, base_auc = best_arm(primary_block, is_baseline)
    reasons = []
    if plan_arm is None:
        reasons.append("no plan head (L12/L20/L12+L20/EOS) produced a matched AUC")
        return {"status": "FAIL", "pass": False, "best_plan_arm": None,
                "best_plan_auc_matched": None, "best_plan_lo95": None,
                "best_baseline_arm": base_arm, "best_baseline_auc_matched": base_auc,
                "margin_over_best_baseline": None, "reasons": reasons}
    entry = primary_block["arms"][plan_arm]["primary_0_vs_ge2"]
    lo = entry.get("auc_matched_t_lsym_lo95")
    margin = (plan_auc - base_auc) if (plan_auc is not None and base_auc is not None) else None
    if plan_auc is None or plan_auc < G1_AUC_MIN:
        reasons.append(f"best plan matched AUC {plan_auc} < {G1_AUC_MIN}")
    if lo is None or lo < G1_LO95_MIN:
        reasons.append(f"utterance-bootstrap lo95 {lo} < {G1_LO95_MIN} (or unavailable)")
    if margin is None or margin < G1_MARGIN:
        reasons.append(f"margin over best baseline {margin} < {G1_MARGIN} "
                       f"(best baseline {base_arm}={base_auc})")
    # Active-speech co-gate (Neon fix): 1-2-left vs >=6-left excludes
    # trailing silence by construction, so silence-duration/VAD shortcuts
    # cannot pass it. The carried arm must clear the same floor + margin.
    act_entry = primary_block["arms"].get(plan_arm, {}).get(
        "active_1to2_vs_ge6", {})
    plan_active = act_entry.get("auc_matched_t_lsym")
    base_arm_active, base_active = best_arm(
        primary_block, is_baseline, contrast="active_1to2_vs_ge6")
    active_margin = (plan_active - base_active) if (
        plan_active is not None and base_active is not None) else None
    if plan_active is None or plan_active < G1_AUC_MIN:
        reasons.append(f"active-contrast plan AUC {plan_active} < {G1_AUC_MIN} "
                       "(or unavailable)")
    if active_margin is None or active_margin < G1_MARGIN:
        reasons.append(f"active-contrast margin {active_margin} < {G1_MARGIN} "
                       f"(best baseline {base_arm_active}={base_active})")
    passed = not reasons
    if not passed and plan_auc is not None and base_auc is not None \
            and plan_auc <= base_auc + 0.03:
        reasons.append("FALSIFIER: best plan head <= best baseline + 0.03 — "
                       "H_readout dead for the tested taps/forms (do not "
                       "escalate readout capacity post-hoc)")
    return {"status": "PASS" if passed else "FAIL", "pass": bool(passed),
            "best_plan_arm": plan_arm,
            "best_plan_auc_matched": plan_auc, "best_plan_lo95": lo,
            "best_plan_ci95": entry.get("auc_matched_t_lsym_ci95"),
            "best_baseline_arm": base_arm,
            "best_baseline_auc_matched": base_auc,
            "margin_over_best_baseline": margin,
            "best_plan_active_auc": plan_active,
            "best_baseline_active_arm": base_arm_active,
            "best_baseline_active_auc": base_active,
            "active_margin": active_margin, "reasons": reasons}


def transfer_gate(block, carried_arm, label, require_lift=False):
    if block is None:
        return {"status": "NOT_TESTED", "pass": None, "carried_arm": carried_arm,
                "reasons": [f"{label} panel not provided"]}
    entry = block["arms"].get(carried_arm) if carried_arm else None
    if entry is None:
        return {"status": "NOT_TESTED", "pass": None, "carried_arm": carried_arm,
                "carried_auc_matched": None,
                "reasons": [f"carried arm {carried_arm!r} unavailable on "
                            f"{label} panel (tap absent or fit failed); "
                            f"skipped={block['skipped']}"]}
    auc = entry["primary_0_vs_ge2"]["auc_matched_t_lsym"]
    passed = auc is not None and auc >= G2_AUC_MIN
    reasons = [] if passed else [f"carried-arm {label} matched AUC {auc} < {G2_AUC_MIN}"]
    base_arm_t, base_auc_t = best_arm(block, is_baseline_arm)
    if require_lift:
        # G2a (Neon fix): carried head must beat the target panel's OWN
        # acoustic/clock ceiling, not merely clear an absolute floor.
        if not (auc is not None and base_auc_t is not None and auc > base_auc_t):
            passed = False
            reasons.append(f"carried AUC {auc} does not exceed {label} panel "
                           f"best baseline {base_arm_t}={base_auc_t}")
    return {"status": "PASS" if passed else "FAIL", "pass": bool(passed),
            "carried_arm": carried_arm, "carried_auc_matched": auc,
            "carried_lo95": entry["primary_0_vs_ge2"].get(
                "auc_matched_t_lsym_lo95"),
            "panel_best_baseline_arm": base_arm_t,
            "panel_best_baseline_auc": base_auc_t,
            "require_lift_over_panel_baseline": bool(require_lift),
            "reasons": reasons}


def _item_identity_keys(it):
    keys = {("filename", it.get("filename")), ("text", it.get("text") or "")}
    for f, v in (it.get("speaker_fields") or {}).items():
        if v:
            keys.add((f, v))
    return {k for k in keys if k[1] not in (None, "")}


def exclude_overlapping(train_items, test_items):
    """Drop train items sharing filename/text/speaker identity with any test
    item (Neon fix: G2a/G2b must not train on the test utterances/speakers).
    Returns (kept, n_dropped)."""
    test_keys = set()
    for it in test_items:
        test_keys |= _item_identity_keys(it)
    kept, dropped = [], 0
    for it in train_items:
        if _item_identity_keys(it) & test_keys:
            dropped += 1
        else:
            kept.append(it)
    return kept, dropped


# ------------------------------------------------------------------ main --
def taps_census_only(freecap_dir, label):
    npzs = sorted(glob.glob(os.path.join(str(freecap_dir), "tf", "probe",
                                         "item_*.npz")))
    if not npzs:
        fail(f"[{label}] no captures: {freecap_dir}/tf/probe/item_*.npz")
    counts, shapes = Counter(), {}
    for p in npzs:
        dz = np.load(p)
        for k in dz.files:
            counts[k] += 1
            shapes.setdefault(k, list(dz[k].shape))
    return {"dir": str(freecap_dir), "n_npz": len(npzs),
            "key_counts": dict(counts), "example_shapes_first_seen": shapes,
            "has_Z": counts.get("Z", 0) == len(npzs),
            "has_L12": counts.get("L12", 0) == len(npzs),
            "has_L20": counts.get("L20", 0) == len(npzs),
            "has_z_pre_eos": counts.get("z_pre_eos", 0) == len(npzs)}


def panel_summary(panel):
    census = panel_tap_census(panel)
    return {
        "label": panel["label"], "dir": panel["dir"],
        "oracle": panel["oracle"], "hashes": panel["hashes"],
        "n_npz": panel["n_npz"], "n_traces": panel["n_traces"],
        "n_usable_items": len(panel["items"]),
        "n_frames_total": int(sum(it["T"] for it in panel["items"])),
        "n_excluded": len(panel["excluded"]),
        "excluded_examples": panel["excluded"][:20],
        "eos_len_mismatch_items": panel["eos_len_mismatch_items"],
        "tap_census": census,
        "coverage_counts": {
            "coverage_ge_0.999": int(sum(1 for it in panel["items"]
                                         if it["coverage"] >= 0.999)),
            "coverage_lt_0.999": int(sum(1 for it in panel["items"]
                                         if it["coverage"] < 0.999)),
        },
    }


def strip_block(block):
    """JSON-safe copy of an evaluation block (drop scores/models/data)."""
    if block is None:
        return None
    return {"arms": block["arms"], "bin_info": block["bin_info"],
            "skipped": block["skipped"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--freecap", required=True, help="primary FREECAP-style dir")
    ap.add_argument("--oracle", help="oracle JSON (required unless --taps-census-only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--freecap-ar", help="AR FREECAP-style dir (G2a)")
    ap.add_argument("--oracle-ar", help="AR oracle JSON (G2a)")
    ap.add_argument("--freecap-tf", help="TF captures dir (G2b diagnostic)")
    ap.add_argument("--oracle-tf", help="TF oracle JSON (G2b diagnostic)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-bootstrap", type=int, default=200)
    ap.add_argument("--ridge-lam", type=float, default=10.0)
    ap.add_argument("--mlp-hidden", type=int, default=32)
    ap.add_argument("--mlp-epochs", type=int, default=30)
    ap.add_argument("--allow-weak-split", action="store_true",
                    help="allow item split when no speaker fields exist (WEAK)")
    ap.add_argument("--allow-no-z", action="store_true",
                    help="allow missing Z (VAD/Z-ceiling baselines skipped)")
    ap.add_argument("--taps-census-only", action="store_true",
                    help="only census npz keys/shapes per panel, then exit")
    args = ap.parse_args(argv)
    cfg = {"seed": args.seed, "n_bootstrap": args.n_bootstrap,
           "ridge_lam": args.ridge_lam, "mlp_hidden": args.mlp_hidden,
           "mlp_epochs": args.mlp_epochs}
    if bool(args.freecap_ar) != bool(args.oracle_ar):
        fail("--freecap-ar and --oracle-ar must be given together")
    if bool(args.freecap_tf) != bool(args.oracle_tf):
        fail("--freecap-tf and --oracle-tf must be given together")

    if args.taps_census_only:
        panels = {"primary": taps_census_only(args.freecap, "primary")}
        if args.freecap_ar:
            panels["ar"] = taps_census_only(args.freecap_ar, "ar")
        if args.freecap_tf:
            panels["tf"] = taps_census_only(args.freecap_tf, "tf")
        out = {"schema": SCHEMA, "mode": "taps_census_only", "panels": panels,
               "note": "AR H-tap presence check (EOS_TAXONOMY §4.1/§5): "
                       "has_L12/has_L20/has_Z/has_z_pre_eos must hold on "
                       "every npz for the corresponding arm to be testable."}
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1, default=str)
        print("WROTE", args.out)
        return 0

    if not args.oracle:
        fail("--oracle is required unless --taps-census-only")
    panel = load_panel(args.freecap, args.oracle, "primary")
    census = panel_tap_census(panel)
    universal = census["universal"]
    if "Z" not in universal and not args.allow_no_z:
        fail(f"Z tap not universal across primary items "
             f"(counts={census['item_counts']}); acoustic-ceiling/VAD "
             f"baselines uncomputable — refusing unless --allow-no-z. "
             f"Run --taps-census-only to inspect the capture format.")
    plan_universal = [t for t in universal if t in PLAN_TAPS]
    if not plan_universal:
        fail(f"no plan tap (L12/L20/L12+L20/EOS) universal across primary "
             f"items (counts={census['item_counts']}); screen impossible")
    train_items, test_items, split_info = build_disjoint_split(
        panel["items"], allow_weak=args.allow_weak_split)
    taps = [t for t in universal
            if t in universal_taps(train_items) and t in universal_taps(test_items)]
    if not any(t in PLAN_TAPS for t in taps):
        fail(f"no plan tap universal within both split sides (taps={taps})")
    shuffle_tap = ("L12+L20" if "L12+L20" in taps else plan_universal[0])
    primary = evaluate_panel(train_items, test_items, cfg, taps,
                             shuffle_tap=shuffle_tap)
    g1 = gate_g1(primary)
    carried_arm = g1["best_plan_arm"]
    base_arm_name, _ = best_arm(primary, is_baseline_arm)
    panels_out = {"primary": panel_summary(panel)}
    gates = {"G1": g1}
    extra = {}

    if args.freecap_ar:
        ar_panel = load_panel(args.freecap_ar, args.oracle_ar, "ar(G2a)")
        panels_out["ar"] = panel_summary(ar_panel)
        inter = [t for t in taps if t in universal_taps(ar_panel["items"])]
        if inter and any(t in PLAN_TAPS for t in inter):
            tr_items, excl = exclude_overlapping(panel["items"],
                                                 ar_panel["items"])
            if tr_items:
                blk = evaluate_panel(tr_items, ar_panel["items"], cfg, inter,
                                     shuffle_tap=None)
                extra["G2a_pt_to_ar"] = strip_block(blk)
                gates["G2a"] = transfer_gate(blk, carried_arm, "AR",
                                             require_lift=True)
                gates["G2a"]["excluded_train_items_overlap"] = excl
            else:
                extra["G2a_pt_to_ar"] = None
                gates["G2a"] = transfer_gate(None, carried_arm, "AR")
                gates["G2a"]["reasons"] = [
                    "all PT train items overlap AR test identities "
                    f"(excluded={excl}); G2a untestable"]
        else:
            extra["G2a_pt_to_ar"] = None
            gates["G2a"] = transfer_gate(None, carried_arm, "AR")
            gates["G2a"]["reasons"] = [
                f"no plan tap common to PT and AR panels "
                f"(PT taps={taps}, AR census={panel_tap_census(ar_panel)['item_counts']})"]
    else:
        gates["G2a"] = transfer_gate(None, carried_arm, "AR")

    if args.freecap_tf:
        tf_panel = load_panel(args.freecap_tf, args.oracle_tf, "tf(G2b)")
        panels_out["tf"] = panel_summary(tf_panel)
        inter = [t for t in taps if t in universal_taps(tf_panel["items"])
                 and t in universal_taps(test_items)]
        if inter and any(t in PLAN_TAPS for t in inter):
            tr_items, excl = exclude_overlapping(tf_panel["items"], test_items)
            if tr_items:
                blk = evaluate_panel(tr_items, test_items, cfg, inter,
                                     shuffle_tap=None)
                extra["G2b_tf_to_free"] = strip_block(blk)
                gates["G2b"] = transfer_gate(blk, carried_arm, "TF->free")
                gates["G2b"]["status_scope"] = "DIAGNOSTIC ONLY (mechanistic), not generalization"
                gates["G2b"]["excluded_train_items_overlap"] = excl
            else:
                extra["G2b_tf_to_free"] = None
                gates["G2b"] = transfer_gate(None, carried_arm, "TF->free")
                gates["G2b"]["reasons"] = [
                    "all TF train items overlap free-run test identities "
                    f"(excluded={excl}); G2b untestable"]
        else:
            gates["G2b"] = transfer_gate(None, carried_arm, "TF->free")
            gates["G2b"]["reasons"] = [
                f"no plan tap common to TF and free panels (free taps={taps})"]
    else:
        gates["G2b"] = transfer_gate(None, carried_arm, "TF->free")

    result = {
        "schema": SCHEMA,
        "config": {**cfg, "allow_weak_split": args.allow_weak_split,
                   "allow_no_z": args.allow_no_z},
        "panels": panels_out,
        "split": split_info,
        "targets": {
            "remaining": "#phones with end_codec_frame >= t (rec//4)",
            "remaining_frac": "remaining / Lsym (Lsym=n_phones)",
            "complete": "1 iff remaining==0",
            "primary_contrast": "0-left vs >=2-left (rem==1 excluded from training)",
            "active_contrast": "1-2-left vs >=6-left (pre-content-end only)",
            "matched_primary": "within (t, Lsym_bin) strata, pair-weighted",
            "lsym_bin_info_test": primary["bin_info"],
        },
        "primary_pt": strip_block(primary),
        "regression_remaining_frac_ridge": regression_block(
            train_items, test_items, taps, cfg),
        "coverage_sensitivity": coverage_sensitivity(
            primary, carried_arm, base_arm_name),
        "gates": gates,
        "transfer_detail": extra,
        "interpretation_limits": [
            "Screen only: a G1 pass licenses a future EOS-coupled preregistration, not a serving controller (EOS_TAXONOMY §4.1).",
            "Z-only heads are an acoustic ceiling baseline, NOT H_readout confirmation; G1 requires plan lift OVER the Z ceiling (§4.3.2).",
            "No hyperparameter tuning on test speakers; MLP/ridge recipes are fixed a priori. 'Best plan arm' is the max over the pre-registered tap set.",
            "0-left frames include post-speech silence; the active 1-2 vs >=6 contrast and the VAD-on-0-vs->=2 separation quantify that sliver (§4.3.3).",
            "Labels inherit recognizer alignment on generated audio; coverage<1 items are sensitivity-checked, and phones absent from ends are not counted in remaining.",
            "TF->free (G2b) is mechanistic-diagnostic only; PT->AR (G2a) is the generalization gate (§4.3.5).",
            "EOS-tap arm = z_pre_eos (exact EOS-head input); its negative brackets Fallback B (§4.3.2).",
        ],
        "input_paths": {"freecap": args.freecap, "oracle": args.oracle,
                        "freecap_ar": args.freecap_ar, "oracle_ar": args.oracle_ar,
                        "freecap_tf": args.freecap_tf, "oracle_tf": args.oracle_tf},
    }
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1, default=str)
    print(json.dumps({"G1": g1, "G2a": gates["G2a"], "G2b": gates["G2b"]},
                     indent=1, default=str))
    print("WROTE", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
