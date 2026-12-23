"""Sec.69 Track C A2 acoustic-realisation leg (worker CPU via cpu.sh).

Measurer: CTC forced-alignment contrastive score (lv60 snapshot,
stit.ctc_tail). For each pair (single differing segment between host
and mod phone sequences after mapping to the recogniser vocab):
align the HOST sequence on the wav, take the differing phone's frame
span, M = mean per-frame [logp(mod_id) - logp(host_id)] over the span.
Secondary: symmetric span under the mod alignment. Context score:
mean best-path logp per frame outside the target span (host alignment).

Sources per pair: clean_host / clean_mod (Gate-0B evaluator wavs,
cfg9101 anchors) and steered C9/C2/C1/C3 evaluator wavs (cfg9201).
Decision per SUPERVISED_TRACK sec.69 (locked): calibration gate on
anchors, then SUPPORTED-acoustic / NEGATIVE-acoustic / INCONCLUSIVE.

Usage:
  cpu.sh acoustic_leg.py PANEL_PAIRS_JSONL ANCHOR_WAV_DIR \
      CELL_C9_DIR CELL_C2_DIR CELL_C1_DIR CELL_C3_DIR \
      MODEL_SNAPSHOT STIT_SRC OUT_JSON [--threads 3]
CELL_*_DIR are cell evaluator/wav directories.
"""
import glob
import json
import os
import statistics
import sys
from collections import Counter

SOURCES = ("clean_host", "clean_mod", "C9", "C2", "C1", "C3")


def find_wav(wav_dir, pair, side):
    pats = sorted(glob.glob(os.path.join(wav_dir, f"*__{pair}__{side}__*.wav")))
    return pats[0] if pats else None


def pair_phones(stit, vocab, host_ipa, mod_ipa):
    """(host_ids, mod_ids, diff_idx) or (None, reason)."""
    fh = [p for w in host_ipa.split() for p in stit["expected_phones"](w)]
    fm = [p for w in mod_ipa.split() for p in stit["expected_phones"](w)]
    mh = stit["map_phones"](fh, vocab)
    mm = stit["map_phones"](fm, vocab)
    if mh["unmapped"] or mm["unmapped"]:
        return None, "unmapped_phones"
    if mh.get("dropped") or mh.get("collapsed") or mm.get("dropped") or mm.get("collapsed"):
        return None, "phones_dropped_or_collapsed"
    ids_h = [int(x) for x in mh["ids"]]
    ids_m = [int(x) for x in mm["ids"]]
    if len(ids_h) != len(ids_m):
        return None, "length_mismatch"
    diffs = [i for i, (a, b) in enumerate(zip(ids_h, ids_m)) if a != b]
    if len(diffs) != 1:
        return None, f"diff_count_{len(diffs)}"
    return (ids_h, ids_m, diffs[0]), None


def _path_score(lp, path, ids, blank):
    # path convention (stit.ctc_tail.viterbi_states): label position per
    # frame, -1 = blank, 0..L-1 = phone index. (Bug fixed 2026-12-23:
    # consumers previously assumed extended-state indices 2j+1.)
    return float(sum(float(lp[t, blank if s < 0 else ids[s]])
                     for t, s in enumerate(path)))


def measure_wav(lp, stit, ids_h, ids_m, blank, j):
    """Primary M = per-frame total-LL contrast LL(mod) - LL(host)
    (sec.69 as amended); secondary span-restricted contrasts where the
    differing phone receives frames; context = host-alignment mean
    best-path logp per frame."""
    import numpy as np
    path_h = stit["viterbi_states"](lp, ids_h, blank)
    if path_h is None:
        return None, "infeasible_hostspan"
    path_m = stit["viterbi_states"](lp, ids_m, blank)
    if path_m is None:
        return None, "infeasible_modspan"
    T = lp.shape[0]
    if T == 0:
        return None, "empty_audio"
    score_h = _path_score(lp, path_h, ids_h, blank)
    score_m = _path_score(lp, path_m, ids_m, blank)
    out = {"M": (score_m - score_h) / T, "context": score_h / T}
    for label, path, ids, other in (("M_hostspan", path_h, ids_h, ids_m),
                                    ("M_modspan", path_m, ids_m, ids_h)):
        frames = [t for t, s in enumerate(path) if s == j]
        if frames:
            v = float(np.mean([lp[t, other[j]] - lp[t, ids[j]] for t in frames]))
            out[label] = v if label == "M_hostspan" else -v
        else:
            out[label] = None
    return out, None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _bootstrap_ci(diffs, seed=20261223, n_boot=4000):
    import random
    diffs = list(diffs)
    if not diffs:
        return None
    rng = random.Random(seed)
    n = len(diffs)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(n_boot))
    return [boots[int(0.025 * (n_boot - 1))], boots[int(0.975 * (n_boot - 1))]]


def decide(records):
    """Sec.69 locked decision over per-pair source records.

    records: {pair: {source: {"M": float, "context": float} or None}}
    Pure (no IO) for unit tests.
    """
    pairs = sorted(records)
    n_total = len(pairs)

    def have(pair, src):
        r = records[pair].get(src)
        return r if isinstance(r, dict) and r.get("M") is not None else None

    def paired(a, b):
        return [(p, have(p, a)["M"] - have(p, b)["M"]) for p in pairs
                if have(p, a) is not None and have(p, b) is not None]

    rep = {"n_pairs_total": n_total, "coverage": {}, "calibration": {},
           "medians": {}, "paired": {}, "verdict": "INCONCLUSIVE", "reasons": []}
    scored_pairs = [p for p in pairs if have(p, "clean_host") and have(p, "clean_mod")]
    rep["coverage"]["anchors"] = f"{len(scored_pairs)}/{n_total}"
    full = [p for p in pairs if all(have(p, s) for s in SOURCES)]
    rep["coverage"]["all_sources"] = f"{len(full)}/{n_total}"
    if n_total == 0 or len(scored_pairs) < 0.5 * n_total or len(full) < 0.5 * n_total:
        rep["reasons"].append("INCONCLUSIVE-coverage")
        return rep
    for src in SOURCES:
        rep["medians"][src] = _median([have(p, src)["M"] for p in pairs if have(p, src)])
    pos_ok = sum(1 for p in scored_pairs if have(p, "clean_mod")["M"] > 0)
    neg_ok = sum(1 for p in scored_pairs if have(p, "clean_host")["M"] < 0)
    rep["calibration"] = {"n": len(scored_pairs), "mod_positive": pos_ok,
                          "host_negative": neg_ok}
    if not (rep["medians"]["clean_mod"] > 0 and rep["medians"]["clean_host"] < 0
            and len(scored_pairs) >= 6
            and pos_ok >= 0.75 * len(scored_pairs)
            and neg_ok >= 0.75 * len(scored_pairs)):
        rep["reasons"].append("INCONCLUSIVE-measurer-calibration")
        return rep
    d_c1_c9 = paired("C1", "C9")
    d_c1_c3 = paired("C1", "C3")
    rep["paired"]["C1_minus_C9"] = {
        "n": len(d_c1_c9), "median": _median([v for _, v in d_c1_c9]),
        "ci95": _bootstrap_ci([v for _, v in d_c1_c9]),
        "sign_positive": sum(1 for _, v in d_c1_c9 if v > 0)}
    rep["paired"]["C1_minus_C3"] = {
        "n": len(d_c1_c3), "median": _median([v for _, v in d_c1_c3]),
        "ci95": _bootstrap_ci([v for _, v in d_c1_c3])}
    ctx = [(p, have(p, "C1")["context"] - have(p, "C9")["context"])
           for p in pairs if have(p, "C1") and have(p, "C9")
           and have(p, "C1").get("context") is not None
           and have(p, "C9").get("context") is not None]
    anchor_ctx = []
    for p in pairs:
        if have(p, "clean_mod") and have(p, "clean_host") \
                and have(p, "clean_mod").get("context") is not None \
                and have(p, "clean_host").get("context") is not None:
            anchor_ctx.append(abs(have(p, "clean_mod")["context"]
                                  - have(p, "clean_host")["context"]))
    rep["paired"]["context_C1_minus_C9"] = {
        "n": len(ctx), "median": _median([v for _, v in ctx]),
        "ci95": _bootstrap_ci([v for _, v in ctx]),
        "anchor_context_absdiff_median": _median(anchor_ctx)}
    a = rep["paired"]["C1_minus_C9"]
    b = rep["paired"]["C1_minus_C3"]
    dose_ok = all(rep["medians"][s] is not None for s in ("C9", "C2", "C1")) and \
        rep["medians"]["C9"] <= rep["medians"]["C2"] <= rep["medians"]["C1"]
    rep["dose_monotone_descriptive"] = bool(dose_ok)
    if (a["median"] is not None and a["median"] > 0 and a["ci95"] is not None
            and a["ci95"][0] > 0 and a["n"] > 0
            and a["sign_positive"] >= 0.75 * a["n"]
            and b["median"] is not None and b["median"] > 0
            and b["ci95"] is not None and b["ci95"][0] > 0):
        rep["verdict"] = "SUPPORTED-acoustic"
        rep["reasons"].append("sec69_primary_specificity_pass")
        return rep
    if a["ci95"] is not None and a["ci95"][0] <= 0 <= a["ci95"][1] \
            and (a["n"] == 0 or a["sign_positive"] < 0.75 * a["n"]):
        rep["verdict"] = "NEGATIVE-acoustic"
        rep["reasons"].append("c1_c9_ci_includes_zero_sign_weak")
        return rep
    rep["reasons"].append("sec69_gates_not_met")
    return rep


def decide69c(records, controls=None, nontarget_dM=None, anchor_in_real_iqr=None):
    """Sec.69c hardened locked decision (Neon consultation #2 adopted).

    records: {pair: {source: {"M": float} or None}} with M = locked
    acoustic-probe score. controls: {"muffled_median": float|None,
    "random_median": float|None} — median paired score shifts of the
    negative controls vs clean_host / C9 respectively.
    nontarget_dM: {pair: float} non-target oral-vowel score shift C1-C9.
    anchor_in_real_iqr: bool from the scoring script (synthetic anchor
    medians inside held-out real distribution, 1.5x IQR extension).
    Pure (no IO) for unit tests.
    """
    controls = controls or {}
    pairs = sorted(records)
    n_total = len(pairs)

    def have(pair, src):
        r = records[pair].get(src)
        return r if isinstance(r, dict) and r.get("M") is not None else None

    def paired(a, b):
        return [(p, have(p, a)["M"] - have(p, b)["M"]) for p in pairs
                if have(p, a) is not None and have(p, b) is not None]

    rep = {"n_pairs_total": n_total, "coverage": {}, "calibration": {},
           "gates": {}, "paired": {}, "verdict": "INCONCLUSIVE", "reasons": []}
    scored = [p for p in pairs if have(p, "clean_host") and have(p, "clean_mod")]
    full = [p for p in pairs if all(have(p, s) for s in SOURCES)]
    rep["coverage"] = {"anchors": f"{len(scored)}/{n_total}",
                       "all_sources": f"{len(full)}/{n_total}"}
    if n_total == 0 or len(scored) < 0.5 * n_total or len(full) < 0.5 * n_total:
        rep["reasons"].append("INCONCLUSIVE-coverage")
        return rep
    g_diffs = paired("clean_mod", "clean_host")
    g_ac = _median([v for _, v in g_diffs])
    g_sign = sum(1 for _, v in g_diffs if v > 0)
    rep["calibration"] = {"n": len(scored), "G_ac": g_ac,
                          "G_sign_positive": g_sign,
                          "anchor_in_real_iqr": anchor_in_real_iqr}
    cal_ok = (g_ac is not None and g_ac > 0 and len(scored) >= 6
              and g_sign >= 0.75 * len(g_diffs)
              and anchor_in_real_iqr is True)
    rep["gates"]["anchor_calibration"] = bool(cal_ok)
    if not cal_ok:
        rep["reasons"].append("INCONCLUSIVE-measurer-calibration")
        return rep
    a = paired("C1", "C9")
    b = paired("C1", "C3")
    a_med, a_ci = _median([v for _, v in a]), _bootstrap_ci([v for _, v in a])
    b_med, b_ci = _median([v for _, v in b]), _bootstrap_ci([v for _, v in b])
    a_sign = sum(1 for _, v in a if v > 0)
    rep["paired"]["C1_minus_C9"] = {"n": len(a), "median": a_med, "ci95": a_ci,
                                    "sign_positive": a_sign}
    rep["paired"]["C1_minus_C3"] = {"n": len(b), "median": b_med, "ci95": b_ci}
    nt = [abs(v) for v in (nontarget_dM or {}).values() if v is not None]
    nt_med = _median(nt)
    rep["paired"]["nontarget_abs_median"] = nt_med
    muff = controls.get("muffled_median")
    rand = controls.get("random_median")
    gates = {
        "effect_floor_0.25G": bool(a_med is not None and a_med >= 0.25 * g_ac),
        "ci_excludes_0": bool(a_ci is not None and a_ci[0] > 0),
        "sign_75pct": bool(len(a) > 0 and a_sign >= 0.75 * len(a)),
        "specificity_C3": bool(b_med is not None and b_med > 0
                               and b_ci is not None and b_ci[0] > 0),
        "muffled_control": (None if muff is None else bool(muff < 0.15 * g_ac)),
        "random_control": (None if rand is None else bool(rand < 0.15 * g_ac)),
        "nontarget_preserved": (None if nt_med is None else bool(nt_med < 0.15 * g_ac)),
    }
    rep["gates"].update(gates)
    if all(v is True for v in gates.values()):
        rep["verdict"] = "SUPPORTED-acoustic"
        rep["reasons"].append("sec69c_all_gates_pass")
        return rep
    if a_ci is not None and a_ci[1] < 0.20 * g_ac:
        rep["verdict"] = "NEGATIVE-acoustic"
        rep["reasons"].append("equivalence_bound_0.20G")
        return rep
    if (gates["effect_floor_0.25G"] and gates["ci_excludes_0"]
            and gates["sign_75pct"] and gates["specificity_C3"]
            and gates["random_control"] is None):
        rep["reasons"].append("descriptive_pass_random_control_not_run")
    elif not all(v is True for v in gates.values()):
        rep["reasons"].append("sec69c_gates_not_met")
    return rep


def main(argv):
    (panel_path, anchor_dir, c9_dir, c2_dir, c1_dir, c3_dir,
     model_dir, stit_src, out_path) = argv[1:10]
    threads = 3
    if "--threads" in argv:
        threads = int(argv[argv.index("--threads") + 1])
    sys.path.insert(0, os.path.abspath(stit_src))
    from stit.ctc_tail import expected_phones, map_phones, viterbi_states
    stit = {"expected_phones": expected_phones, "map_phones": map_phones,
            "viterbi_states": viterbi_states}
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(threads)
    vocab = {k: int(v) for k, v in
             json.load(open(os.path.join(model_dir, "vocab.json"))).items()}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir).eval()

    rows = [json.loads(l) for l in open(panel_path) if l.strip()]
    ipas = {}
    for r in rows:
        ipas[r["filename"]] = str(r.get("ipa") or "")
    pairs = sorted({fn[:-len("__base")] for fn in ipas if fn.endswith("__base")})
    cell_dirs = {"C9": c9_dir, "C2": c2_dir, "C1": c1_dir, "C3": c3_dir}
    records, reasons = {}, Counter()
    for pair in pairs:
        host_ipa = ipas.get(pair + "__base", "")
        mod_ipa = ipas.get(pair + "__replace_nasal", "")
        got, why = pair_phones(stit, vocab, host_ipa, mod_ipa)
        rec = {}
        if got is None:
            reasons[why] += 1
            records[pair] = {s: None for s in SOURCES}
            continue
        ids_h, ids_m, j = got
        wavs = {"clean_host": find_wav(anchor_dir, pair, "base"),
                "clean_mod": find_wav(anchor_dir, pair, "replace_nasal")}
        for cell, d in cell_dirs.items():
            wavs[cell] = find_wav(d, pair, "base")
        for src, wav in wavs.items():
            if wav is None:
                reasons[f"wav_missing_{src}"] += 1
                rec[src] = None
                continue
            x, sr = sf.read(wav, dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            x16 = x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
            inp = fx(x16, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                logits = model(**inp).logits[0].float()
            lp = torch.log_softmax(logits, dim=-1).numpy()
            meas, why2 = measure_wav(lp, stit, ids_h, ids_m, blank, j)
            if meas is None:
                reasons[why2] += 1
                rec[src] = None
            else:
                rec[src] = meas
        records[pair] = rec
    decision = decide(records)
    out = {"records": records, "reasons": dict(reasons), "decision": decision,
           "model_snapshot": model_dir, "panel": panel_path}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({"decision": decision, "reasons": dict(reasons)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
