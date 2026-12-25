"""M1 probe screen analysis (BD_PREREG + INDUCTION_PREREG deconfounded split).

Reads TFPROBE-M1 cell dirs: <cell>/tf/probe/item_{i:05d}.npz (residual
layers + z_pre_eos float16) and <cell>/tf/tf_traces.jsonl (filenames in
arm order). Targets: manip-aware fractional content progress.
Phone-uniform-rate assumption within the speech span (documented limit);
nucleus-weighted variant weights phones by cumulative nucleus count.

Cells expected: ptbase ptslow ptfast ptpause pttrunc ptsuffix ptmismatch
(+ de* mirrors). Manip mappings:
- base: p = t/T
- slow (dup every 4th): orig_frame(t) = t - (t+1)//4 ... duplicates at
  orig indices 3,7,11 -> manip index of orig frame j = j + (j+1)//4 + (also duplicate) -> invert by counting.
- fast (drop every 5th): orig_frame(t) = t + (t+1)//4 (dropped 4,9,14..)
- pause (silence insert at ins, len K): orig = t for t<ins; ins for ins<=t<ins+K; t-K after.
- trunc (last 25 speech frames cut): stream = orig[:T-25] then silence tail; p = min(t,T-25)/T.
- suffix (70% own + donor tail): p advances to 0.7 at cut then frozen-at-0.7
  is WRONG target for terminal AUC; for regression MAE use p=min(t/T,0.7)+... we use
  regression targets only pre-divergence; terminal complete score = p_hat at end.
- mismatch (donor GT): content target undefined vs own text; terminal complete
  score = p_hat at end (should stay low). Excluded from regression MAE.

Baselines: Clock t/T_manip_total_speech; VAD-Clock = manip speech frames
elapsed (excl. inserts/tails) / total manip speech frames.
Active-speech masking: frames before first speech and after manip speech
end excluded from MAE (dead-tail discipline).

usage: m1_analysis.py ROOT CELL... [--out OUT.json] [--lam 10]
ROOT contains <cell>/tf/... ; cells named as dirs under ROOT.
Manifest per lang for speaker/IPA: --manifest-pt / --manifest-de paths.
"""
import json, os, sys
import numpy as np

def load_cell(root, cell):
    tfdir = os.path.join(root, cell, "tf")
    traces = [json.loads(l) for l in open(os.path.join(tfdir, "tf_traces.jsonl")) if l.strip()]
    items = []
    for i, tr in enumerate(traces):
        p = os.path.join(tfdir, "probe", f"item_{i:05d}.npz")
        if not os.path.exists(p):
            items.append(None); continue
        z = np.load(p)
        items.append({"trace": tr, "data": {k: z[k] for k in z.files}})
    return traces, items

def tend_of(tr):
    # tf_traces rows: use tend fields if present else gt_total from items
    for k in ("tend_eff", "tend_frames", "gt_tend_frames"):
        if tr.get(k):
            return float(tr[k])
    return None

def manip_progress(cell_kind, t, T):
    """content-progress target at manip frame t (0-based), T=orig speech frames."""
    if cell_kind == "slow":
        # manip idx -> orig idx: duplicates inserted after orig 3,7,11...
        # orig j occupies manip j + (j+1)//4 ticks... invert: count dups before t
        # dup frames are those where manip frame repeats previous orig frame.
        # manip index m corresponds orig: m - (m+1)//5 approx inverse of dup-every-4.
        orig = t - (t + 1) // 5
        return min(max(orig, 0), T) / T
    if cell_kind == "fast":
        orig = t + (t + 1) // 4
        return min(max(orig, 0), T) / T
    return min(t, T) / T

def ridge_fit(X, y, lam):
    Xm = X.mean(0); Xc = X - Xm; ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, Xm, ym

def ridge_pred(model, X):
    w, Xm, ym = model
    return ym + (X - Xm) @ w

def auc(pos, neg):
    if not pos or not neg: return None
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else (0.5 if p == n else 0.0)
    return w / (len(pos) * len(neg))

KIND = {"ptbase": "base", "ptslow": "slow", "ptfast": "fast", "ptpause": "pause",
        "pttrunc": "trunc", "ptsuffix": "suffix", "ptmismatch": "mismatch",
        "debase": "base", "deslow": "slow", "defast": "fast", "depause": "pause",
        "detrunc": "trunc", "desuffix": "suffix", "demismatch": "mismatch",
        "pttextsuffix": "suffix", "pttextmismatch": "mismatch",
        "pttextextend": "textextend"}

def cell_arrays(root, cell, manifest_by_file):
    traces, items = load_cell(root, cell)
    kind = KIND.get(cell, cell)
    rows = []
    for it in items:
        if it is None: continue
        tr = it["trace"]; fn = tr.get("filename")
        man = manifest_by_file.get(fn, {})
        T = tend_of(tr)
        if T is None and man.get("duration"):
            T = float(man["duration"]) * 12.5
        if T is None: continue
        T = int(round(T))
        data = it["data"]
        z = data.get("z_pre_eos")
        if z is None or len(z) == 0: continue
        layers = sorted(int(k[1:]) for k in data if k.startswith("L") and k[1:].isdigit()
                        and f"L{k[1:]}_steps" in data)
        # step-tagged alignment: intersect z steps with every layer's steps
        zsteps = data.get("z_steps")
        if zsteps is not None and layers:
            common = set(int(x) for x in zsteps)
            for L in layers:
                common &= set(int(x) for x in data[f"L{L}_steps"])
            common = sorted(common)
            if not common:
                continue
            def _take(arr, steps_arr):
                pos = {int(s): i for i, s in enumerate(steps_arr)}
                idx = [pos[s] for s in common]
                return arr[idx]
            feats = {"z": _take(z.astype(np.float64), zsteps)}
            for L in layers:
                a = data[f"L{L}"].astype(np.float64)
                a = a[:, 0, :] if a.ndim == 3 else a
                feats[f"L{L}"] = _take(a, data[f"L{L}_steps"])
            t_ofs = np.array(common, dtype=np.float64)
        else:
            feats = {"z": z.astype(np.float64)}
            for L in layers:
                a = data[f"L{L}"].astype(np.float64)
                feats[f"L{L}"] = a[:, 0, :] if a.ndim == 3 else a
            t_ofs = np.arange(len(z), dtype=np.float64)
        n = len(t_ofs)
        t = t_ofs
        if kind == "slow":
            p = np.array([manip_progress("slow", int(x), T) for x in t])
            speech_end_manip = T + T // 4
        elif kind == "fast":
            p = np.array([manip_progress("fast", int(x), T) for x in t])
            speech_end_manip = T - T // 5
        elif kind == "pause":
            ins = int(tr.get("ins") or T // 2); K = int(tr.get("insert_len") or 25)
            orig = np.where(t < ins, t, np.where(t < ins + K, ins, t - K))
            p = np.minimum(orig, T) / T
            speech_end_manip = T + K
        elif kind == "trunc":
            p = np.minimum(t, T - 25) / T
            speech_end_manip = T - 25
        elif kind == "suffix":
            cut = int(0.7 * T)
            p = np.minimum(t, cut) / T
            speech_end_manip = T
        elif kind == "mismatch":
            p = np.zeros(n)
            speech_end_manip = T
        elif kind == "textextend":
            # extended text ~+33% words (manifest construction); plan target
            # advances over the extended denominator, acoustics end at T.
            p = np.minimum(t, T) / (T * 1.33)
            speech_end_manip = T
        else:
            p = np.minimum(t, T) / T
            speech_end_manip = T
        active = (t < speech_end_manip)
        clock = np.minimum(t, speech_end_manip) / max(1, speech_end_manip)
        if kind == "pause":
            vad_cum = np.where(t < ins, t, np.where(t < ins + K, ins, t - K))
            vad = np.minimum(vad_cum, T) / T
        elif kind == "slow":
            vad = p.copy()
        elif kind == "fast":
            vad = p.copy()
        else:
            vad = clock.copy()
        rows.append({"filename": fn, "speaker": man.get("speaker"),
                     "feats": feats, "p": p, "clock": clock, "vad": vad,
                     "active": active, "T": T, "kind": kind})
    return rows

def speaker_split(rows):
    spks = sorted({str(r["speaker"]) for r in rows if r["speaker"]})
    tr = {s for i, s in enumerate(spks) if i % 2 == 0}
    return tr

def eval_probe(train_rows, test_rows, feat_key, lam):
    X = np.concatenate([r["feats"][feat_key] for r in train_rows])
    y = np.concatenate([r["p"] for r in train_rows])
    model = ridge_fit(X, y, lam)
    out = {}
    for r in test_rows:
        pred = ridge_pred(model, r["feats"][feat_key])
        m = r["active"]
        out[r["filename"]] = {
            "mae_active": float(np.mean(np.abs(pred[m] - r["p"][m]))) if m.any() else None,
            "mae_clock": float(np.mean(np.abs(r["clock"][m] - r["p"][m]))) if m.any() else None,
            "mae_vad": float(np.mean(np.abs(r["vad"][m] - r["p"][m]))) if m.any() else None,
            "terminal": float(pred[-1]) if len(pred) else None,
            "pred": pred, "row": r}
    return out, model

def main():
    argv = sys.argv[1:]
    out_path = None; lam = 10.0; manifests = {}
    pos = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--out": out_path = argv[i+1]; i += 2
        elif a == "--lam": lam = float(argv[i+1]); i += 2
        elif a.startswith("--manifest-"): manifests[a.split("-",1)[1]] = argv[i+1]; i += 2
        else: pos.append(a); i += 1
    root, cells = pos[0], pos[1:]
    man_by_file = {}
    for lang, mp in manifests.items():
        for l in open(mp):
            if l.strip():
                r = json.loads(l)
                if r.get("filename"): man_by_file[r["filename"]] = r
    data = {}
    for c in cells:
        try:
            data[c] = cell_arrays(root, c, man_by_file)
        except Exception as e:
            print(f"cell {c} load failed: {e!r}"); data[c] = []
        print(c, "items", len(data[c]))
    base_cell = next((c for c in cells if c.endswith("base")), cells[0])
    base = data[base_cell]
    tr_spk = speaker_split(base)
    def split_rows(rows):
        return ([r for r in rows if str(r["speaker"]) in tr_spk],
                [r for r in rows if str(r["speaker"]) not in tr_spk])
    feat_keys = ["z"] + sorted({k for r in base for k in r["feats"] if k != "z"})
    results = {"cells": cells, "lam": lam, "probes": {}}
    base_tr, base_te = split_rows(base)
    for fk in feat_keys:
        res = {}
        # BASE-only probe (I-a): train BASE-train, test all cells' test items
        evs = {}
        for c in cells:
            _, te = split_rows(data[c])
            if not te: continue
            ev, _ = eval_probe(base_tr, te, fk, lam)
            evs[c] = ev
            maes = [v["mae_active"] for v in ev.values() if v["mae_active"] is not None]
            maec = [v["mae_clock"] for v in ev.values() if v["mae_clock"] is not None]
            maev = [v["mae_vad"] for v in ev.values() if v["mae_vad"] is not None]
            res[c] = {"mae": float(np.mean(maes)) if maes else None,
                      "mae_clock": float(np.mean(maec)) if maec else None,
                      "mae_vad": float(np.mean(maev)) if maev else None,
                      "n": len(maes)}
        # terminal AUC complete (base) vs suffix/mismatch + false-complete at BASE 95% thr
        base_term = [v["terminal"] for v in evs.get(base_cell, {}).values()]
        thr = float(np.quantile(base_term, 0.05)) if base_term else None
        for c in cells:
            if KIND.get(c) in ("suffix", "mismatch") and c in evs:
                neg = [v["terminal"] for v in evs[c].values()]
                res[c]["terminal_auc_vs_base"] = auc(base_term, neg)
                if thr is not None:
                    res[c]["false_complete_at_base95"] = (
                        float(np.mean([t >= thr for t in neg])) if neg else None)
        # deconfounded probe: train BASE+SLOW+PAUSE train-items, test held-out warp + suffix/mismatch/trunc
        dec_cells = [c for c in cells if KIND.get(c) in ("base", "slow", "pause")]
        dec_tr = []
        for c in dec_cells:
            tr_, _ = split_rows(data[c]); dec_tr += tr_
        dec = {}
        for c in cells:
            _, te = split_rows(data[c])
            if not te or not dec_tr: continue
            ev, _ = eval_probe(dec_tr, te, fk, lam)
            maes = [v["mae_active"] for v in ev.values() if v["mae_active"] is not None]
            dec[c] = {"mae": float(np.mean(maes)) if maes else None, "n": len(maes)}
            if KIND.get(c) in ("suffix", "mismatch"):
                neg = [v["terminal"] for v in ev.values()]
                # complete reference: deconfounded predictions on BASE test
                evb, _ = eval_probe(dec_tr, split_rows(base)[1], fk, lam)
                dec[c]["terminal_auc_vs_base"] = auc([v["terminal"] for v in evb.values()], neg)
        res["_deconfounded"] = dec
        res["_thr_base95_terminal"] = thr
        results["probes"][fk] = res
        print("feat", fk, "base-only MAEs:", {c: (round(res[c]["mae"],3) if res[c]["mae"] is not None else None) for c in cells if c in res})
    if out_path:
        json.dump(results, open(out_path, "w"), indent=1)
        print("wrote", out_path)

if __name__ == "__main__":
    main()
