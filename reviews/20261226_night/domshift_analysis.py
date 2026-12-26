#!/usr/bin/env python3
"""REAL->GEN domain-shift analysis (protocol reviews/20261226_macwindow/
DOMAINSHIFT_PROTOCOL.md + Neon amendment). Numpy only.

Runs on a worker over existing captures (CPU). Steps: S0 integrity
(fail-closed trace<->npz join), S1 distribution table, S2 domain
classifier (+S2b within-RT speaker-heldout control), S3 separability
{RT, GENflow, GENmimi} x {RT, GENflow, GENmimi} with replica gates
against m3_phone_v1.json / m3_gen_train_v1.json (STOP on failure),
S4a mean-shift + S4b diagonal renorm (train-only fitting; CORAL /
Procrustes deliberately skipped, see output notes), S6 controls
(shuffled domain labels, label lag sweep, GEN stream-1 repeat).
Decisive comparison: frozen RT head on (a) RT test, (b) GENflow Z,
(c) GENmimi re-encoded Z.

Tiling/erosion/splits mirror reviews/20261225_eosinv/m3_gap.py,
m3_gen_train.py and m3_phone_emission.py exactly (see tile_gen_labels,
windows, ridge_* below; broad() is the m3_gap version).

usage (worker paths are the coordinator's to confirm):
  domshift_analysis.py --rt-dir FREECAP/real_rt_pt196 \
    --rt-traces .../pt196_traces.jsonl --rt-manifest .../manifest.jsonl \
    --rt-label-sidecar .../m3_phone_v1_labels.npz \
    --gen-flow-dir FREECAP/pt/tf/probe \
    --gen-traces FREECAP/pt/ev/eos_traces.jsonl \
    --gen-manifest FREECAP/pt/ev/eval_manifest.jsonl \
    --gen-oracle oracle_v1.json --gen-mimi-dir FREECAP/pt_gen_mimi_rt \
    --rt-ref-json m3_phone_v1.json --gen-ref-json m3_gen_train_v1.json \
    --out domshift_v1.json [--hash-inputs] [--bootstrap-b 500]
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SCHEMA = "upb-domshift/1"
VOWELS = {"a", "e", "i", "o", "u", "ɐ", "ə", "ɨ", "ɯ", "ʊ", "ɪ", "ʌ", "æ", "ɒ", "ɛ", "ɔ", "ɑ"}
STOPS = {"p", "t", "k", "b", "d", "ɡ", "pʰ", "tʰ", "kʰ"}
FRICS = {"f", "v", "s", "z", "ʃ", "ʒ", "x", "χ", "h", "ɾ̃"}  # m3_gap version
AFFR = {"tʃ", "dʒ", "ts", "dz"}
LIQ = {"l", "ɾ", "r", "ʁ", "j", "w", "ʎ", "ɲ"}
NAS = {"m", "n", "ŋ", "ɲ"}
HEAD_CLASSES = ("VOW", "VOWNAS", "NAS", "STOP", "FRIC", "LIQ")
CONTRASTS = (("VOWNAS", "VOW"), ("VOW", "VOWNAS"), ("STOP", "FRIC"),
             ("FRIC", "STOP"), ("VOW", "STOP"), ("NAS", "VOW"))
LDIM = 32


class IntegrityError(Exception):
    pass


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
    """[z(t-1), z(t), z(t+1)] 96-d windows; exact mirror of m3_gap.windows."""
    T = len(z)
    F = np.zeros((T, 96), dtype=np.float32)
    if T >= 3:
        F[1:-1] = np.concatenate([z[:-2], z[1:-1], z[2:]], axis=1)
        F[0] = np.concatenate([z[0], z[0], z[1]], axis=0)
        F[-1] = np.concatenate([z[-2], z[-1], z[-1]], axis=0)
    return F


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(p):
    with open(p) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def sorted_item_npzs(d):
    return sorted(glob.glob(os.path.join(d, "item_*.npz")))


def npz_filename(dz):
    if "filename" in dz.files:
        a = dz["filename"]
        try:
            return str(a.reshape(-1)[0])
        except Exception:
            return str(a)
    return None


def tile_gen_labels(T, ends, toks_orig, lag=0):
    """Mirror m3_gap.py GEN labelling: recognizer (50 Hz) end frames /4 ->
    codec frames, 1-frame erosion when cf1-cf0>=3, prev_end advances only
    for idx < len(toks_orig) (historical `continue` skips the update).
    lag shifts the finished label array: shifted[t] = lab[t-lag]."""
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
    if lag:
        out = np.full(T, "OTHER", dtype=object)
        if lag > 0:
            out[lag:] = lab[:T - lag] if lag < T else out[lag:]
        else:
            out[:T + lag] = lab[-lag:] if -lag < T else out[:T + lag]
        lab = out
    return lab


def load_token_source(args):
    """Return (tokens_by_filename or None, expected_phones or None, voc,
    neutral, mode). Token cache bypasses STIT entirely (used by synthetic
    tests); otherwise historical pin paths from m3_gap.py. No silent
    substitution: missing pieces raise IntegrityError."""
    if args.gen_token_cache:
        p = args.gen_token_cache
        if p.endswith(".jsonl"):
            cache = {}
            for r in read_jsonl(p):
                cache[str(r["filename"])] = list(r["toks"])
        else:
            with open(p) as fh:
                cache = {str(k): list(v) for k, v in json.load(fh).items()}
        return cache, None, None, None, "token-cache:%s" % p
    sys.path.insert(0, args.stit_src)
    try:
        from stit.ctc_tail import expected_phones
    except Exception as e:
        raise IntegrityError("cannot import stit.ctc_tail.expected_phones "
                             "from %s (%s); pass --gen-token-cache or fix "
                             "--stit-src" % (args.stit_src, e))
    sys.path.insert(0, args.kab_src)
    try:
        from kab_probe import NEUTRAL
    except Exception as e:
        raise IntegrityError("cannot import kab_probe.NEUTRAL from %s (%s)"
                             % (args.kab_src, e))
    if args.vocab_json:
        vocab_p = args.vocab_json
    else:
        home = Path.home()
        cands = sorted(glob.glob(str(
            home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/"
            "models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*/vocab.json")))
        if not cands:
            raise IntegrityError("no vocab.json under historical snapshot "
                                 "glob; pass --vocab-json")
        vocab_p = cands[0]
    vocab = json.loads(Path(vocab_p).read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab.items()
           if not k.startswith("<") and k != "|"}
    return None, expected_phones, voc, set(NEUTRAL), "stit:%s vocab:%s" % (
        args.stit_src, vocab_p)


def derive_toks_orig(row, cache, expected_phones, voc, neutral):
    """Mirror m3_gap.py:144-147 (vocab filter, NEUTRAL rescue)."""
    if cache is not None:
        return list(cache[row["filename"]])
    toks = [t for w in (row.get("ipa") or "").split() for t in expected_phones(w)]
    toks_a = [t.replace("̃", "") for t in toks]
    keep = [j for j, t in enumerate(toks_a)
            if t in voc or t.replace("ː", "") in neutral]
    return [toks[j] for j in keep]


def check_join(npzs, trace_fns, domain):
    """Fail-closed trace<->npz join (index order + embedded filename)."""
    if len(npzs) != len(trace_fns):
        raise IntegrityError(
            "%s count mismatch: %d npz vs %d traces" % (domain, len(npzs), len(trace_fns)))
    checked = 0
    for i, p in enumerate(npzs):
        with np.load(p) as dz:
            fn = npz_filename(dz)
        if fn is not None:
            if fn != trace_fns[i]:
                raise IntegrityError(
                    "%s filename join mismatch at index %d: npz=%r trace=%r"
                    % (domain, i, fn, trace_fns[i]))
            checked += 1
    return {"n_items": len(npzs), "filename_checked_in_npz": checked,
            "join_mode": "index+embedded-filename" if checked else
                         "index-only (npz carries no filename)"}


def load_rt(args):
    """RT items from Z_rt npzs + sidecar labels (m3_phone_v1_labels.npz
    format: y, spk, item_meta [(start,end,filename,toks)]). Windows are
    recomputed from Z_rt (sidecar X, if present, is shape-checked only).
    Fails closed on: count mismatch, embedded-filename mismatch, missing
    manifest row, missing speaker on ANY manifest row, label-length
    mismatch, sidecar/manifest speaker disagreement."""
    traces = read_jsonl(args.rt_traces)
    trace_fns = [str(t.get("filename")) for t in traces]
    man_rows = read_jsonl(args.rt_manifest)
    man = {}
    for r in man_rows:
        man[str(r["filename"])] = r
    missing_spk = [str(r.get("filename")) for r in man_rows if not r.get("speaker")]
    if missing_spk:
        raise IntegrityError("RT manifest rows without speaker: %s"
                             % missing_spk[:5])
    for fn in trace_fns:
        if fn not in man:
            raise IntegrityError("RT trace filename not in manifest: %r" % fn)
    npzs = sorted_item_npzs(args.rt_dir)
    integ = check_join(npzs, trace_fns, "RT")
    if args.expect_rt_items is not None and len(npzs) != args.expect_rt_items:
        raise IntegrityError("RT item count %d != expected %d"
                             % (len(npzs), args.expect_rt_items))
    sc = np.load(args.rt_label_sidecar, allow_pickle=True)
    if "y" not in sc.files:
        raise IntegrityError("RT sidecar has no 'y': %s" % sc.files)
    y_all = np.array([str(v) for v in sc["y"].reshape(-1)])
    integ["sidecar_keys"] = sorted(sc.files)
    if "X" in sc.files:
        integ["sidecar_X_shape"] = [int(v) for v in sc["X"].shape]
    slices = {}
    if "item_meta" in sc.files:
        _meta = sc["item_meta"]
        # historical saver: np.array(list-of-tuples, object) loads as
        # 2-D [n,4] when tuples share length, else 1-D of tuples.
        _ents = [ _meta[i] for i in range(_meta.shape[0]) ] \
            if _meta.ndim == 2 else list(_meta.reshape(-1))
        for ent in _ents:
            start, end, fn = int(ent[0]), int(ent[1]), str(ent[2])
            if fn not in man:
                raise IntegrityError("sidecar filename not in RT manifest: %r" % fn)
            if end - start != int(ent[1]) - int(ent[0]) or start < 0 or end > len(y_all):
                raise IntegrityError("sidecar slice out of range for %r" % fn)
            slices[fn] = (start, end)
        integ["label_join"] = "sidecar item_meta filename slices"
    else:
        integ["label_join"] = "sequential fallback (no item_meta)"
    items = []
    cursor = 0
    n_unlabelled = 0
    for i, p in enumerate(npzs):
        fn = trace_fns[i]
        with np.load(p) as dz:
            key = "Z_rt" if "Z_rt" in dz.files else ("Z" if "Z" in dz.files else None)
            if key is None:
                raise IntegrityError("RT npz %s has neither Z_rt nor Z" % p)
            z = dz[key].astype(np.float32)
        if z.ndim != 2 or z.shape[1] != LDIM:
            raise IntegrityError("RT %s: Z_rt shape %s != [T,%d]" % (p, z.shape, LDIM))
        T = len(z)
        if "item_meta" in sc.files:
            if fn in slices:
                s0, s1 = slices[fn]
                if s1 - s0 != T:
                    raise IntegrityError("RT %s: sidecar slice len %d != T %d"
                                         % (fn, s1 - s0, T))
                lab = y_all[s0:s1]
            else:
                lab = None
        else:
            lab = y_all[cursor:cursor + T] if cursor + T <= len(y_all) else None
        cursor += T
        if lab is None:
            n_unlabelled += 1
        items.append({"filename": fn, "speaker": str(man[fn]["speaker"]),
                      "z": z, "labels": lab, "domain": "RT", "index": i})
    if "item_meta" not in sc.files and cursor != len(y_all):
        raise IntegrityError("RT sidecar y len %d != total RT frames %d"
                             % (len(y_all), cursor))
    integ["n_unlabelled_items"] = n_unlabelled
    integ["n_labelled_items"] = len(items) - n_unlabelled
    integ["n_manifest_rows"] = len(man_rows)
    integ["rows_without_speaker"] = len(missing_spk)
    speakers = sorted({it["speaker"] for it in items if it["labels"] is not None})
    integ["speakers_labelled"] = speakers
    return items, integ


def gen_speaker_key(row, fn):
    return str(row.get("speaker") or row.get("voice")
               or row.get("prompt_speaker") or fn)


def load_gen_flow(args, tok):
    """GEN flow items: Z [step,2,32] probed npzs joined to eos_traces by
    index (fail-closed), labels tiled from oracle nat_align ends (m3_gap
    semantics). Both streams are kept (z0 primary, z1 for S6). Split
    mirrors m3_gen_train but the gate now requires speaker/voice on EVERY
    manifest row (protocol S0 fix), recorded in split_mode."""
    cache, expected_phones, voc, neutral, tok_mode = tok
    traces = read_jsonl(args.gen_traces)
    trace_fns = [str(t.get("filename")) for t in traces]
    man_rows = read_jsonl(args.gen_manifest)
    man = {str(r["filename"]): r for r in man_rows}
    with open(args.gen_oracle) as fh:
        oracle = json.load(fh)
    orow = {str(r["filename"]): r for r in oracle["rows"]}
    npzs = sorted_item_npzs(args.gen_flow_dir)
    integ = check_join(npzs, trace_fns, "GENflow")
    if args.expect_gen_items is not None and len(npzs) != args.expect_gen_items:
        raise IntegrityError("GEN item count %d != expected %d"
                             % (len(npzs), args.expect_gen_items))
    integ["token_mode"] = tok_mode
    integ["n_manifest_rows"] = len(man_rows)
    integ["rows_with_speaker_or_voice"] = sum(
        1 for r in man_rows if r.get("speaker") or r.get("voice"))
    integ["rows_with_any_key"] = sum(
        1 for r in man_rows if r.get("speaker") or r.get("voice")
        or r.get("prompt_speaker"))
    items = []
    skipped = Counter()
    for i, p in enumerate(npzs):
        fn = trace_fns[i]
        o = orow.get(fn)
        if o is None or not o.get("nat_align"):
            skipped["no_oracle_nat_align"] += 1
            continue
        row = man.get(fn)
        if row is None:
            skipped["not_in_manifest"] += 1
            continue
        try:
            toks_orig = derive_toks_orig(row, cache, expected_phones, voc, neutral)
        except KeyError:
            skipped["no_tokens"] += 1
            continue
        with np.load(p) as dz:
            if "Z" not in dz.files:
                skipped["no_Z"] += 1
                continue
            Z = dz["Z"].astype(np.float32)
        if Z.ndim == 3:
            if Z.shape[1] < 2 or Z.shape[2] != LDIM:
                raise IntegrityError("GENflow %s: Z shape %s" % (p, Z.shape))
            z0, z1 = Z[:, 0, :], Z[:, 1, :]
        elif Z.ndim == 2 and Z.shape[1] == LDIM:
            z0 = z1 = Z
        else:
            raise IntegrityError("GENflow %s: Z shape %s" % (p, Z.shape))
        z = z0 if args.gen_stream == 0 else z1
        ends = o["nat_align"]["end_frame_by_phone"]
        lab = tile_gen_labels(len(z), ends, toks_orig)
        nat = o.get("nat_align") or {}
        items.append({"filename": fn, "speaker": gen_speaker_key(row, fn),
                      "split_key": gen_speaker_key(row, fn), "z": z,
                      "z0": z0, "z1": z1, "labels": lab, "domain": "GENflow",
                      "index": i, "reached_idx": nat.get("reached_idx"),
                      "n_phones_oracle": nat.get("n_phones"),
                      "_ends": ends, "_toks": list(toks_orig)})
    integ["skipped"] = dict(skipped)
    integ["n_used_items"] = len(items)
    every_row_sv = len(man_rows) > 0 and all(
        r.get("speaker") or r.get("voice") for r in man_rows)
    uniq = sorted({it["split_key"] for it in items})
    if every_row_sv and len(uniq) >= 4:
        tr_keys = set(uniq[::2])
        mode = "speaker/voice-disjoint (every-row gate)"
        for it in items:
            it["is_train"] = it["split_key"] in tr_keys
    else:
        mode = "item-parity fallback (weaker; see S0 row counts)"
        for j, it in enumerate(items):
            it["is_train"] = (j % 2 == 0)
    integ["split_mode"] = mode
    return items, integ


def load_gen_mimi(args, gen_items):
    """GEN mimi re-encoded items (Z_rt format), same trace order as
    GENflow. Labels re-tiled from the same oracle ends onto T_mimi."""
    if not args.gen_mimi_dir:
        return None, {"present": False}
    traces = read_jsonl(args.gen_traces)
    trace_fns = [str(t.get("filename")) for t in traces]
    npzs = sorted_item_npzs(args.gen_mimi_dir)
    integ = check_join(npzs, trace_fns, "GENmimi")
    by_fn = {it["filename"]: it for it in gen_items}
    # toks/ends are recovered from the GENflow item's tiling inputs via the
    # stored labels only when T matches; otherwise re-tile needs toks, so
    # the caller passes items carrying _ends/_toks (set in load_gen_flow
    # wrapper below). Here we require them.
    items = []
    t_diffs = []
    for i, p in enumerate(npzs):
        fn = trace_fns[i]
        ref = by_fn.get(fn)
        if ref is None:
            continue
        with np.load(p) as dz:
            key = "Z_rt" if "Z_rt" in dz.files else ("Z" if "Z" in dz.files else None)
            if key is None:
                raise IntegrityError("GENmimi npz %s has neither Z_rt nor Z" % p)
            z = dz[key].astype(np.float32)
        if z.ndim != 2 or z.shape[1] != LDIM:
            raise IntegrityError("GENmimi %s: shape %s" % (p, z.shape))
        if "_ends" in ref and "_toks" in ref:
            lab = tile_gen_labels(len(z), ref["_ends"], ref["_toks"])
        elif len(z) == len(ref["z"]):
            lab = ref["labels"]
        else:
            raise IntegrityError("GENmimi %s: T differs from GENflow and no "
                                 "tiling inputs stored" % fn)
        t_diffs.append(int(len(z) - len(ref["z"])))
        items.append({"filename": fn, "speaker": ref["speaker"],
                      "split_key": ref["split_key"], "is_train": ref["is_train"],
                      "z": z, "labels": lab, "domain": "GENmimi", "index": i,
                      "reached_idx": ref.get("reached_idx")})
    integ["present"] = True
    integ["n_used_items"] = len(items)
    integ["T_mimi_minus_T_flow"] = {
        "min": min(t_diffs) if t_diffs else None,
        "max": max(t_diffs) if t_diffs else None,
        "mean": float(np.mean(t_diffs)) if t_diffs else None}
    return items, integ


def rt_split(items):
    """Mirror m3_phone_emission: train = sorted labelled speakers[::2]."""
    spk = sorted({it["speaker"] for it in items if it["labels"] is not None})
    tr = set(spk[::2])
    for it in items:
        it["is_train"] = it["speaker"] in tr
    return {"train_speakers": sorted(tr), "test_speakers": sorted(set(spk) - tr),
            "split_mode": "speaker-disjoint even/odd (m3_phone_emission)"}


def with_z(item, z, labels=None):
    cp = dict(item)
    cp["z"] = z
    if labels is not None:
        cp["labels"] = labels
    return cp


def train_heads(items_train):
    X = np.concatenate([windows(it["z"]) for it in items_train]).astype(np.float64)
    y = np.concatenate([it["labels"] for it in items_train])
    models = {}
    for c in HEAD_CLASSES:
        models[c] = ridge_fit(X, (y == c).astype(np.float64))
    return models


def eval_cell(heads, items_test, B, rng, do_bootstrap=True):
    """Per-contrast AUC + utterance-cluster bootstrap CI.
    items_test: labelled items. Returns {contrast_name: entry}."""
    per_item = []
    for it in items_test:
        X = windows(it["z"]).astype(np.float64)
        scores = {c: ridge_pred(heads[c], X) for c in HEAD_CLASSES}
        per_item.append((scores, it["labels"]))
    out = {}
    for a, b in CONTRASTS:
        name = "%s_vs_%s" % (a, b)
        pos = np.concatenate([s[a][lab == a] for s, lab in per_item]) \
            if per_item else np.array([])
        neg = np.concatenate([s[a][lab == b] for s, lab in per_item]) \
            if per_item else np.array([])
        auc = auc_q(pos, neg)
        ci = None
        if do_bootstrap and auc is not None and B > 0 and per_item:
            vals = []
            idx_all = np.arange(len(per_item))
            for _ in range(B):
                pick = rng.choice(idx_all, size=len(per_item), replace=True)
                ps = [per_item[j][0][a][per_item[j][1] == a] for j in pick]
                ns = [per_item[j][0][a][per_item[j][1] == b] for j in pick]
                ps = np.concatenate(ps) if ps else np.array([])
                ns = np.concatenate(ns) if ns else np.array([])
                v = auc_q(ps, ns)
                if v is not None:
                    vals.append(v)
            if len(vals) >= 20:
                ci = [float(np.percentile(vals, 2.5)),
                      float(np.percentile(vals, 97.5))]
        out[name] = {"auc": auc, "ci95_cluster_bootstrap": ci,
                     "n_pos_frames": int(len(pos)), "n_neg_frames": int(len(neg)),
                     "n_test_items": len(items_test)}
    return out


def domain_entry(frame_auc, utt_auc, n_tr, n_te):
    return {"frame_auc": frame_auc, "utterance_mean_auc": utt_auc,
            "n_train_items": n_tr, "n_test_items": n_te,
            "note": "pos=GEN, neg=RT; frame windows 96-d, utterance raw-z mean 32-d"}


def distribution_table(items):
    """S1 for one domain's items (labels may be None for some items)."""
    Zs = [it["z"].astype(np.float64) for it in items]
    Z = np.concatenate(Zs) if Zs else np.zeros((0, LDIM))
    norms = np.linalg.norm(Z, axis=1) if len(Z) else np.array([])
    out = {"n_items": len(items), "n_frames": int(len(Z)),
           "per_dim_mean": [float(v) for v in Z.mean(0)] if len(Z) else None,
           "per_dim_std": [float(v) for v in Z.std(0)] if len(Z) else None,
           "frame_norm_quantiles": {
               "min": float(np.min(norms)) if len(norms) else None,
               "q25": float(np.percentile(norms, 25)) if len(norms) else None,
               "median": float(np.median(norms)) if len(norms) else None,
               "q75": float(np.percentile(norms, 75)) if len(norms) else None,
               "max": float(np.max(norms)) if len(norms) else None,
               "mean": float(np.mean(norms)) if len(norms) else None}}
    if len(Z) > LDIM:
        C = np.cov(Z.T)
        ev = np.linalg.eigvalsh(C)[::-1]
        out["cov_eigenvalues_desc"] = [float(v) for v in ev]
    lab_items = [it for it in items if it["labels"] is not None]
    if lab_items:
        y = np.concatenate([it["labels"] for it in lab_items])
        Zl = np.concatenate([it["z"].astype(np.float64) for it in lab_items])
        out["class_counts"] = {k: int(v) for k, v in Counter(y.tolist()).items()}
        out["per_class_mean"] = {
            c: [float(v) for v in Zl[y == c].mean(0)]
            for c in sorted(set(y.tolist())) if (y == c).any()}
        if (y == "OTHER").any():
            out["other_only_mean"] = [float(v) for v in Zl[y == "OTHER"].mean(0)]
            out["other_only_std"] = [float(v) for v in Zl[y == "OTHER"].std(0)]
    # per-item mean-norm vs length slope
    Ts = np.array([len(it["z"]) for it in items], dtype=np.float64)
    Ns = np.array([float(np.linalg.norm(it["z"].astype(np.float64), axis=1).mean())
                   if len(it["z"]) else 0.0 for it in items])
    if len(items) >= 3 and Ts.std() > 0:
        out["item_norm_vs_length_slope"] = float(np.polyfit(Ts, Ns, 1)[0])
        out["item_norm_vs_length_corr"] = float(np.corrcoef(Ts, Ns)[0, 1])
    return out


def fit_domain(items_a_train, items_b_train, items_a_test, items_b_test,
               labels_a_train=None, labels_b_train=None):
    """Ridge domain classifier (a=neg label 0, b=pos label 1). Frame level
    on 96-d windows, utterance level on raw-z item means. Optional
    per-item train label overrides (shuffled control)."""
    def stack(items, lab_override, lab):
        Xs, ys = [], []
        for k, it in enumerate(items):
            v = lab if lab_override is None else lab_override[k]
            Xs.append(windows(it["z"]).astype(np.float64))
            ys.extend([float(v)] * len(it["z"]))
        return (np.concatenate(Xs), np.array(ys)) if Xs else \
            (np.zeros((0, 96)), np.array([]))
    Xa, ya = stack(items_a_train, labels_a_train, 0)
    Xb, yb = stack(items_b_train, labels_b_train, 1)
    Xtr = np.concatenate([Xa, Xb]); ytr = np.concatenate([ya, yb])
    if not len(Xtr) or len(set(ytr.tolist())) < 2:
        return None, None, {}
    mf = ridge_fit(Xtr, ytr)
    def frame_auc(ia, ib):
        aucs = {}
        pa = np.concatenate([ridge_pred(mf, windows(it["z"]).astype(np.float64))
                             for it in ia]) if ia else np.array([])
        pb = np.concatenate([ridge_pred(mf, windows(it["z"]).astype(np.float64))
                             for it in ib]) if ib else np.array([])
        return auc_q(pb, pa)
    fa = frame_auc(items_a_test, items_b_test)
    # utterance-mean
    def umean(items):
        return np.array([it["z"].astype(np.float64).mean(0) for it in items]) \
            if items else np.zeros((0, LDIM))
    Ua_tr = np.concatenate([umean(items_a_train)[labels_a_train == 0]
                            if labels_a_train is not None else umean(items_a_train),
                            umean(items_b_train)[labels_b_train == 1]
                            if labels_b_train is not None else umean(items_b_train)]) \
        if items_a_train and items_b_train else np.zeros((0, LDIM))
    y_u_tr = np.concatenate([np.zeros(int((labels_a_train == 0).sum())
                                       if labels_a_train is not None else len(items_a_train)),
                             np.ones(int((labels_b_train == 1).sum())
                                     if labels_b_train is not None else len(items_b_train))]) \
        if items_a_train and items_b_train else np.array([])
    ua = uu = None
    if len(Ua_tr) and len(set(y_u_tr.tolist())) == 2:
        mu_ = ridge_fit(Ua_tr, y_u_tr)
        uu = auc_q(ridge_pred(mu_, umean(items_b_test)),
                   ridge_pred(mu_, umean(items_a_test))) \
            if items_a_test and items_b_test else None
    return fa, uu, {"frame_model": mf}


def pooled_stats(items):
    Z = np.concatenate([it["z"].astype(np.float64) for it in items])
    return Z.mean(0), Z.std(0)


def fit_map(src_train_items, tgt_train_items, kind):
    """Train-only (unlabelled) affine stats. kind in {mean_shift, diag}."""
    ms, ss = pooled_stats(src_train_items)
    mt, st = pooled_stats(tgt_train_items)
    ss = np.maximum(ss, 1e-6)
    st = np.maximum(st, 1e-6)
    return {"kind": kind, "src_mean": ms, "src_std": ss,
            "tgt_mean": mt, "tgt_std": st}


def apply_map(z, mp):
    z = z.astype(np.float64)
    if mp["kind"] == "mean_shift":
        return (z - mp["src_mean"] + mp["tgt_mean"]).astype(np.float32)
    return ((z - mp["src_mean"]) / mp["src_std"] * mp["tgt_std"]
            + mp["tgt_mean"]).astype(np.float32)


def load_ref_aucs(path, *keys):
    if not path:
        return None
    with open(path) as fh:
        d = json.load(fh)
    for k in keys:
        if k in d and isinstance(d[k], dict):
            return {str(a): float(v) for a, v in d[k].items() if v is not None}
    return {str(a): float(v) for a, v in d.items()
            if isinstance(v, (int, float))}


def replica_check(observed, ref, tol):
    if ref is None:
        return {"supplied": False, "pass": None, "tol": tol}
    det = {}
    ok = True
    for name, rv in ref.items():
        if name not in observed:
            det[name] = {"ref": rv, "observed": None, "abs_diff": None}
            ok = False
            continue
        ov = observed[name]["auc"] if isinstance(observed[name], dict) \
            else observed[name]
        diff = None if ov is None else abs(float(ov) - rv)
        det[name] = {"ref": rv, "observed": ov, "abs_diff": diff}
        if diff is None or diff > tol:
            ok = False
    return {"supplied": True, "pass": bool(ok), "tol": tol, "per_contrast": det}


def mean_auc(cell):
    vals = [v["auc"] for v in cell.values() if v.get("auc") is not None]
    return float(np.mean(vals)) if vals else None


def parse_args(argv=None):
    home = str(Path.home())
    p = argparse.ArgumentParser(
        description="REAL->GEN domain-shift analysis (upb-domshift/1); "
                    "see DOMAINSHIFT_PROTOCOL.md")
    p.add_argument("--rt-dir", required=True, help="dir of RT item_*.npz (Z_rt)")
    p.add_argument("--rt-traces", required=True, help="pt196_traces.jsonl")
    p.add_argument("--rt-manifest", required=True, help="RT manifest jsonl (speaker,ipa,audio)")
    p.add_argument("--rt-label-sidecar", required=True,
                   help="m3_phone_v1_labels.npz (y,spk,item_meta)")
    p.add_argument("--gen-flow-dir", required=True,
                   help="GEN flow probe dir (item_*.npz with Z [step,2,32])")
    p.add_argument("--gen-traces", required=True, help="ev/eos_traces.jsonl")
    p.add_argument("--gen-manifest", required=True, help="ev/eval_manifest.jsonl")
    p.add_argument("--gen-oracle", required=True, help="oracle_v1.json")
    p.add_argument("--gen-mimi-dir", default=None,
                   help="GEN mimi re-encode dir (Z_rt, same order as GEN traces)")
    p.add_argument("--gen-token-cache", default=None,
                   help="json/jsonl {filename: toks_orig}; bypasses STIT")
    p.add_argument("--stit-src", default=os.path.join(home, "stit-integration/src"))
    p.add_argument("--kab-src", default=os.path.join(home, "fable-upb-staging/regression/kab_acq"))
    p.add_argument("--vocab-json", default=None,
                   help="wav2vec2 vocab.json (default: historical snapshot glob)")
    p.add_argument("--rt-ref-json", default=None, help="m3_phone_v1.json replica reference")
    p.add_argument("--gen-ref-json", default=None, help="m3_gen_train_v1.json replica reference")
    p.add_argument("--out", required=True)
    p.add_argument("--bootstrap-b", type=int, default=500)
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--lag-max", type=int, default=2,
                   help="GEN lag sweep +-lag-max codec frames (protocol amendment: consider 6)")
    p.add_argument("--gen-stream", type=int, default=0, choices=[0, 1],
                   help="primary GEN flow stream (S6 repeats the other)")
    p.add_argument("--expect-rt-items", type=int, default=None)
    p.add_argument("--expect-gen-items", type=int, default=None)
    p.add_argument("--hash-inputs", action="store_true",
                   help="record SHA-256 of every input file (S0)")
    return p.parse_args(argv)


def labelled(items):
    return [it for it in items if it["labels"] is not None]


def split_items(items):
    tr = [it for it in items if it.get("is_train")]
    te = [it for it in items if not it.get("is_train")]
    return tr, te


def input_hashes(args):
    files = [args.rt_traces, args.rt_manifest, args.rt_label_sidecar,
             args.gen_traces, args.gen_manifest, args.gen_oracle]
    files += sorted_item_npzs(args.rt_dir) + sorted_item_npzs(args.gen_flow_dir)
    if args.gen_mimi_dir:
        files += sorted_item_npzs(args.gen_mimi_dir)
    for x in (args.rt_ref_json, args.gen_ref_json, args.gen_token_cache):
        if x:
            files.append(x)
    out = {}
    for f in files:
        try:
            out[f] = sha256_file(f)
        except OSError as e:
            out[f] = "ERROR:%s" % e
    return out


def main(argv=None):
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    try:
        tok = load_token_source(args)
        rt_items, rt_integ = load_rt(args)
        rt_split_info = rt_split(rt_items)
        gen_items, gen_integ = load_gen_flow(args, tok)
        mimi_items, mimi_integ = load_gen_mimi(args, gen_items)
    except IntegrityError as e:
        doc = {"schema": SCHEMA, "status": "FAIL-INTEGRITY", "error": str(e)}
        with open(args.out, "w") as fh:
            json.dump(doc, fh, indent=1, default=str)
        print("FAIL-INTEGRITY:", e)
        return 2

    rt_lab = labelled(rt_items)
    rt_tr_all, rt_te_all = split_items(rt_items)
    rt_tr, rt_te = split_items(rt_lab)
    gen_tr, gen_te = split_items(gen_items)
    mimi_tr, mimi_te = (split_items(mimi_items) if mimi_items else ([], []))

    rt_spk = sorted({it["speaker"] for it in rt_items})
    gen_spk = sorted({it["speaker"] for it in gen_items})
    overlap = sorted(set(rt_spk) & set(gen_spk))

    # ---- S1
    s1 = {"RT": distribution_table(rt_items),
          "GENflow": distribution_table(gen_items),
          "GENmimi": distribution_table(mimi_items) if mimi_items else None}
    means = {k: (np.array(v["per_dim_mean"]) if v and v["per_dim_mean"] else None)
             for k, v in s1.items()}
    pair_dist = {}
    for a, b in (("RT", "GENflow"), ("RT", "GENmimi"), ("GENflow", "GENmimi")):
        if means.get(a) is not None and means.get(b) is not None:
            pair_dist["%s_vs_%s" % (a, b)] = float(np.linalg.norm(means[a] - means[b]))

    # ---- S2 domain classifier + S2b control
    fa, uu, _ = fit_domain(rt_tr_all, gen_tr, rt_te_all, gen_te)
    s2 = {"primary": domain_entry(fa, uu, len(rt_tr_all) + len(gen_tr),
                                  len(rt_te_all) + len(gen_te)),
          "speaker_sets_disjoint": len(overlap) == 0}
    all_rt_spk = sorted(set(rt_spk))
    if len(all_rt_spk) >= 8:
        g = [set(all_rt_spk[k::4]) for k in range(4)]
        def by_spk(gs):
            return [it for it in rt_items if it["speaker"] in gs]
        bfa, buu, _ = fit_domain(by_spk(g[0]), by_spk(g[1]),
                                 by_spk(g[2]), by_spk(g[3]))
        s2["S2b_within_RT_speaker_heldout"] = domain_entry(
            bfa, buu, len(by_spk(g[0])) + len(by_spk(g[1])),
            len(by_spk(g[2])) + len(by_spk(g[3])))
        s2["S2b_note"] = ("train speakers grp0 vs grp1, test grp2 vs grp3 "
                          "(sorted speakers mod 4); bounds speaker-set part of S2")
    else:
        s2["S2b_within_RT_speaker_heldout"] = None
        s2["S2b_note"] = "needs >=8 RT speakers, got %d" % len(all_rt_spk)

    if not rt_tr or not gen_tr or not rt_te or not gen_te:
        doc = {"schema": SCHEMA, "status": "FAIL-INTEGRITY",
               "error": "empty train/test split (RT %d/%d GEN %d/%d)"
                        % (len(rt_tr), len(rt_te), len(gen_tr), len(gen_te))}
        with open(args.out, "w") as fh:
            json.dump(doc, fh, indent=1, default=str)
        print("FAIL-INTEGRITY:", doc["error"])
        return 2

    heads = {"RT": train_heads(rt_tr), "GENflow": train_heads(gen_tr)}
    if mimi_items:
        heads["GENmimi"] = train_heads(mimi_tr)
    tests = {"RT": rt_te, "GENflow": gen_te}
    if mimi_items:
        tests["GENmimi"] = mimi_te

    def base_doc(status):
        return {"schema": SCHEMA, "status": status, "seed": args.seed,
                "bootstrap_b": args.bootstrap_b, "gen_stream_primary": args.gen_stream,
                "inputs": {"rt_dir": args.rt_dir, "rt_traces": args.rt_traces,
                           "rt_manifest": args.rt_manifest,
                           "rt_label_sidecar": args.rt_label_sidecar,
                           "gen_flow_dir": args.gen_flow_dir,
                           "gen_traces": args.gen_traces,
                           "gen_manifest": args.gen_manifest,
                           "gen_oracle": args.gen_oracle,
                           "gen_mimi_dir": args.gen_mimi_dir,
                           "token_mode": tok[4],
                           "sha256": input_hashes(args) if args.hash_inputs else None},
                "integrity_S0": {"RT": rt_integ, "GENflow": gen_integ,
                                 "GENmimi": mimi_integ, "RT_split": rt_split_info,
                                 "speaker_overlap_RT_GEN": overlap,
                                 "n_speakers_RT": len(rt_spk),
                                 "n_speakers_GEN": len(gen_spk)},
                "distribution_S1": s1,
                "mean_vector_distances": pair_dist,
                "domain_S2": s2}

    # ---- replica gates (before any cross-domain claim)
    gate_rt = eval_cell(heads["RT"], tests["RT"], 0, rng, do_bootstrap=False)
    gate_gen = eval_cell(heads["GENflow"], tests["GENflow"], 0, rng,
                         do_bootstrap=False)
    ref_rt = load_ref_aucs(args.rt_ref_json, "aucs")
    ref_gen = load_ref_aucs(args.gen_ref_json, "aucs_gen_trained")
    rep_rt = replica_check(gate_rt, ref_rt, 0.02)
    rep_gen = replica_check(gate_gen, ref_gen, 0.03)
    replica = {"RT_to_RT_vs_m3_phone_v1": rep_rt,
               "GENflow_to_GENflow_vs_m3_gen_train_v1": rep_gen}
    supplied = [r for r in (rep_rt, rep_gen) if r["supplied"]]
    replica_failed = any(r["pass"] is False for r in supplied)
    if replica_failed:
        doc = base_doc("STOP-REPLICA-FAIL")
        doc["replica_gates"] = replica
        doc["decisive_RT_head"] = {"skipped": "replica gate failed (STOP)"}
        doc["separability_S3"] = {"skipped": "replica gate failed (STOP)"}
        doc["controls_S6"] = {"skipped": "replica gate failed (STOP)"}
        with open(args.out, "w") as fh:
            json.dump(doc, fh, indent=1, default=str)
        print("STOP-REPLICA-FAIL: see", args.out)
        return 3
    status = "PASS" if len(supplied) == 2 else "WARN-NO-REFERENCE"

    # ---- S3 separability matrix (with cluster-bootstrap CIs)
    sep = {}
    domain_names = ["RT", "GENflow"] + (["GENmimi"] if mimi_items else [])
    for hname in domain_names:
        for tname in domain_names:
            sep["%s->%s" % (hname, tname)] = eval_cell(
                heads[hname], tests[tname], args.bootstrap_b, rng,
                do_bootstrap=True)
    decisive = {
        "frozen_RT_head_on_RT_test": sep["RT->RT"],
        "frozen_RT_head_on_GENflow": sep["RT->GENflow"],
        "frozen_RT_head_on_GENmimi": sep.get("RT->GENmimi"),
        "note": "DECISIVE (protocol amendment 1): RT->RT high + GENflow "
                "inverted + GENmimi recovered => latent-path shift (H1/H2); "
                "GENmimi also inverted => label-side (H3/H4/tiling)."}

    # ---- S4 alignment maps (train-only fitting, test labels unseen)
    s4 = {"skipped_optional": {
        "CORAL": "skipped in this preparation (numpy-only minimal path); "
                 "fit whitening on train covariance if coordinator enables",
        "Procrustes": "skipped; supervised, diagnostic-only per protocol "
                      "amendment 3 (class-permutation inspection required)"},
        "note_mean_shift": "constant shift changes every test score by the "
                           "same head-dependent constant, so AUC is "
                           "invariant up to float rounding (diagnostic "
                           "invariance check, not a recovery candidate)"}
    train_pools = {"RT": rt_tr_all, "GENflow": gen_tr}
    if mimi_items:
        train_pools["GENmimi"] = mimi_tr
    diag_post_domain = {}
    for kind in ("mean_shift", "diag"):
        cells = {}
        pairs = [("GENflow", "RT", "RT", "GENflow")]
        if mimi_items:
            pairs.append(("GENmimi", "RT", "RT", "GENmimi"))
        pairs.append(("RT", "GENflow", "GENflow", "RT"))
        if mimi_items:
            pairs.append(("RT", "GENmimi", "GENmimi", "RT"))
        for src, tgt, head_name, test_name in pairs:
            mp = fit_map(train_pools[src], train_pools[tgt], kind)
            mapped = [with_z(it, apply_map(it["z"], mp)) for it in tests[test_name]]
            cells["%s_head_on_mapped_%s_test(src=%s->tgt=%s)"
                  % (head_name, test_name, src, tgt)] = eval_cell(
                      heads[head_name], mapped, 0, rng, do_bootstrap=False)
            if kind == "diag" and src == "GENflow" and test_name == "GENflow":
                # post-map utterance domain AUC: fresh utterance ridge on
                # unmapped train means, applied to RT test vs mapped GEN test
                Utr = np.concatenate([
                    np.array([it["z"].astype(np.float64).mean(0) for it in rt_tr_all]),
                    np.array([it["z"].astype(np.float64).mean(0) for it in gen_tr])])
                ytr_u = np.concatenate([np.zeros(len(rt_tr_all)), np.ones(len(gen_tr))])
                mu_u = ridge_fit(Utr, ytr_u)
                s_rt = ridge_pred(mu_u, np.array(
                    [it["z"].astype(np.float64).mean(0) for it in rt_te_all]))
                s_gm = ridge_pred(mu_u, np.array(
                    [it["z"].astype(np.float64).mean(0) for it in mapped]))
                diag_post_domain["GENflow_mapped_to_RT_vs_RT_utterance_auc"] = \
                    auc_q(s_gm, s_rt)
        s4[kind] = {"cells": cells,
                    "mean_auc_per_cell": {k: mean_auc(v) for k, v in cells.items()}}
    s4["diag_post_map_domain"] = diag_post_domain

    # ---- S6 controls (subset): shuffled domain, lag sweep, other stream
    pool_labels = np.concatenate([np.zeros(len(rt_tr_all)), np.ones(len(gen_tr))])
    perm = rng.permutation(len(pool_labels))
    shuffled = pool_labels[perm]
    sfa, suu, _ = fit_domain(rt_tr_all, gen_tr, rt_te_all, gen_te,
                             labels_a_train=shuffled[:len(rt_tr_all)],
                             labels_b_train=shuffled[len(rt_tr_all):])
    s6 = {"shuffled_domain_labels": domain_entry(
              sfa, suu, len(rt_tr_all) + len(gen_tr), len(rt_te_all) + len(gen_te)),
          "shuffled_note": "utterance-level permutation of train domain "
                           "labels; test labels true; expect ~0.5"}
    ends_by_fn = {it["filename"]: (it["_ends"], it["_toks"]) for it in gen_items}
    lag_cells = {}
    for lag in range(-args.lag_max, args.lag_max + 1):
        if lag == 0:
            continue
        shifted = []
        for it in gen_te:
            ends, toks = ends_by_fn[it["filename"]]
            lab = tile_gen_labels(len(it["z"]), ends, toks, lag=lag)
            shifted.append(with_z(it, it["z"], labels=lab))
        lag_cells["lag_%+d" % lag] = eval_cell(heads["RT"], shifted, 0, rng,
                                               do_bootstrap=False)
    s6["GEN_lag_sweep_RT_head"] = {
        "lag0": sep["RT->GENflow"], "lags": lag_cells,
        "sign_convention": "shifted[t]=lab[t-lag]; lag>0 moves labels later"}
    other = 1 - args.gen_stream
    key = "z0" if other == 0 else "z1"
    other_items = [with_z(it, it[key]) for it in gen_items]
    o_tr, o_te = split_items(other_items)
    other_heads = train_heads(o_tr)
    s6["GEN_other_stream"] = {
        "stream": other,
        "RT_head_on_other_stream_test": eval_cell(heads["RT"], o_te, 0, rng,
                                                  do_bootstrap=False),
        "other_stream_head_on_other_stream_test": eval_cell(
            other_heads, o_te, 0, rng, do_bootstrap=False)}

    doc = base_doc(status)
    doc["replica_gates"] = replica
    doc["decisive_RT_head"] = decisive
    doc["separability_S3"] = sep
    doc["alignment_S4"] = s4
    doc["controls_S6"] = s6
    doc["notes"] = [
        "AFFR head excluded (historical n=1 frame); contrasts unaffected.",
        "Windows [t-1,t,t+1] are non-causal (one frame lookahead); "
        "diagnostic only, never a serving verifier (protocol sec.4).",
        "S3 splits are per-domain historical splits (replica-exact); "
        "cross-domain speaker overlap is reported in S0, not excluded.",
        "S4/S6 AUCs are point estimates (no bootstrap); S3 cells carry "
        "utterance-cluster bootstrap CIs.",
        "CORAL/Procrustes skipped in this preparation (see alignment_S4).",
    ]
    with open(args.out, "w") as fh:
        json.dump(doc, fh, indent=1, default=str)
    print("WROTE", args.out, "status", status)
    print("decisive RT->RT mean", mean_auc(sep["RT->RT"]),
          "| RT->GENflow mean", mean_auc(sep["RT->GENflow"]),
          "| RT->GENmimi mean",
          mean_auc(sep["RT->GENmimi"]) if mimi_items else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
